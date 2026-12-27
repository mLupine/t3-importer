use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result};
use serde_json::{Map, Value, json};
use tempfile::NamedTempFile;

use crate::model::{CanonicalProjectSettings, McpTransport, T3ProjectId};
use crate::t3::T3Paths;

#[derive(Debug, Clone, Default)]
pub struct SettingsMergeOutcome {
    pub changed: bool,
    pub added_keys: Vec<String>,
}

fn read_settings_json_with_retry(path: &Path) -> Result<(Option<String>, Value)> {
    let mut last_err = None;
    for attempt in 0..3 {
        if !path.is_file() {
            return Ok((None, json!({})));
        }
        match fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()))
            .and_then(|raw| {
                let val: Value = serde_json::from_str(&raw)
                    .with_context(|| format!("parsing {}", path.display()))?;
                Ok((Some(raw), val))
            }) {
            Ok(pair) => return Ok(pair),
            Err(err) => {
                last_err = Some(err);
                if attempt < 2 {
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("reading {}", path.display())))
}

fn seeded_ledger_path(paths: &T3Paths) -> std::path::PathBuf {
    paths.imported_artifacts_dir.join(".seeded-settings.json")
}

fn load_seeded_keys(paths: &T3Paths) -> BTreeMap<String, BTreeSet<String>> {
    let p = seeded_ledger_path(paths);
    fs::read_to_string(p)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

fn save_seeded_keys(paths: &T3Paths, ledger: &BTreeMap<String, BTreeSet<String>>) -> Result<()> {
    let p = seeded_ledger_path(paths);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent)?;
    }
    let serialized = serde_json::to_string_pretty(ledger)?;
    let mut tmp = NamedTempFile::new_in(&paths.imported_artifacts_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = tmp
            .as_file()
            .set_permissions(fs::Permissions::from_mode(0o600));
    }
    tmp.write_all(serialized.as_bytes())?;
    tmp.write_all(b"\n")?;
    tmp.as_file().sync_all()?;
    tmp.persist(&p)
        .map_err(|e| anyhow::anyhow!("persisting {}: {}", p.display(), e.error))?;
    Ok(())
}

/// Non-destructively merges Claude Code per-project settings into T3 Code's
/// `~/.t3/userdata/settings.json` under `projectSettingsOverrides[project_id]`.
///
/// Guarantees:
/// - Never overwrites an existing T3 override set by the user.
/// - Never re-adds a setting or MCP server that `t3-importer` previously seeded and the user later
///   removed in T3 Code (recorded in `~/.t3/imported/.seeded-settings.json`).
/// - Resolves symlinks so atomic temp+rename updates the target file instead of replacing a symlink.
/// - Checks before persisting whether `settings.json` changed concurrently while merging, and
///   retries cleanly if a live T3 Code server wrote in between.
pub fn merge_project_settings(
    paths: &T3Paths,
    project_id: &T3ProjectId,
    incoming: &CanonicalProjectSettings,
    dry_run: bool,
) -> Result<SettingsMergeOutcome> {
    let target_path = if paths.settings_path.is_symlink() {
        fs::canonicalize(&paths.settings_path).unwrap_or_else(|_| paths.settings_path.clone())
    } else {
        paths.settings_path.clone()
    };

    let mut seeded_all = load_seeded_keys(paths);
    let already_seeded = seeded_all
        .get(project_id.as_str())
        .cloned()
        .unwrap_or_default();

    for attempt in 0..5 {
        let (initial_raw, mut root) = read_settings_json_with_retry(&target_path)?;

        let Some(root_obj) = root.as_object_mut() else {
            anyhow::bail!("{} root JSON is not an object", target_path.display());
        };

        let overrides = root_obj
            .entry("projectSettingsOverrides")
            .or_insert_with(|| json!({}));
        let Some(overrides_obj) = overrides.as_object_mut() else {
            anyhow::bail!("projectSettingsOverrides is not a JSON object");
        };

        let proj_entry = overrides_obj
            .entry(project_id.as_str().to_string())
            .or_insert_with(|| json!({}));
        let Some(proj_obj) = proj_entry.as_object_mut() else {
            anyhow::bail!(
                "projectSettingsOverrides[{}] is not a JSON object",
                project_id.as_str()
            );
        };

        let mut outcome = SettingsMergeOutcome::default();
        let mut newly_seeded = already_seeded.clone();
        let mut ledger_needs_save = false;

        if let Some(sel) = &incoming.default_model_selection {
            if proj_obj.contains_key("defaultModelSelection") {
                if newly_seeded.insert("defaultModelSelection".to_string()) {
                    ledger_needs_save = true;
                }
            } else if !already_seeded.contains("defaultModelSelection") {
                let options: Vec<Value> = sel
                    .options
                    .iter()
                    .map(|o| json!({ "id": o.id, "value": o.value }))
                    .collect();
                proj_obj.insert(
                    "defaultModelSelection".to_string(),
                    json!({
                        "instanceId": sel.instance_id,
                        "model": sel.model,
                        "options": options
                    }),
                );
                outcome.changed = true;
                outcome.added_keys.push("defaultModelSelection".to_string());
                newly_seeded.insert("defaultModelSelection".to_string());
                ledger_needs_save = true;
            }
        }

        if let Some(rm) = incoming.default_runtime_mode {
            if proj_obj.contains_key("defaultRuntimeMode") {
                if newly_seeded.insert("defaultRuntimeMode".to_string()) {
                    ledger_needs_save = true;
                }
            } else if !already_seeded.contains("defaultRuntimeMode") {
                proj_obj.insert(
                    "defaultRuntimeMode".to_string(),
                    Value::String(rm.as_t3_str().to_string()),
                );
                outcome.changed = true;
                outcome.added_keys.push("defaultRuntimeMode".to_string());
                newly_seeded.insert("defaultRuntimeMode".to_string());
                ledger_needs_save = true;
            }
        }

        if !incoming.mcp_servers.is_empty() {
            let mcp_val = proj_obj
                .entry("mcpServers")
                .or_insert_with(|| Value::Object(Map::new()));
            if let Some(mcp_obj) = mcp_val.as_object_mut() {
                for (name, srv) in &incoming.mcp_servers {
                    let seed_key = format!("mcpServers.{name}");
                    if mcp_obj.contains_key(name) {
                        if newly_seeded.insert(seed_key) {
                            ledger_needs_save = true;
                        }
                        continue;
                    }
                    if already_seeded.contains(&seed_key) {
                        // Previously seeded by t3-importer and later deleted by the user in T3 Code!
                        continue;
                    }
                    let mut srv_obj = Map::new();
                    srv_obj.insert("enabled".to_string(), Value::Bool(srv.enabled));
                    if let Some(transport) = &srv.transport {
                        let t_val = match transport {
                            McpTransport::Stdio { command, args, env } => json!({
                                "type": "stdio",
                                "command": command,
                                "args": args,
                                "env": env.iter().map(|e| json!({
                                    "name": e.name,
                                    "value": e.value,
                                    "sensitive": e.sensitive
                                })).collect::<Vec<_>>()
                            }),
                            McpTransport::Http { url, headers } => json!({
                                "type": "http",
                                "url": url,
                                "headers": headers.iter().map(|h| json!({
                                    "name": h.name,
                                    "value": h.value,
                                    "sensitive": h.sensitive
                                })).collect::<Vec<_>>()
                            }),
                        };
                        srv_obj.insert("transport".to_string(), t_val);
                    }
                    mcp_obj.insert(name.clone(), Value::Object(srv_obj));
                    outcome.changed = true;
                    outcome.added_keys.push(seed_key.clone());
                    newly_seeded.insert(seed_key);
                    ledger_needs_save = true;
                }
            }
        }

        if !outcome.changed {
            if ledger_needs_save && !dry_run {
                seeded_all.insert(project_id.as_str().to_string(), newly_seeded);
                let _ = save_seeded_keys(paths, &seeded_all);
            }
            return Ok(outcome);
        }

        if dry_run {
            return Ok(outcome);
        }

        let parent_dir = target_path
            .parent()
            .unwrap_or(&paths.userdata_dir)
            .to_path_buf();
        fs::create_dir_all(&parent_dir)?;
        let existing_perms = fs::metadata(&target_path).ok().map(|m| m.permissions());
        let serialized = serde_json::to_string_pretty(&root)?;
        let mut tmp = NamedTempFile::new_in(&parent_dir)?;
        if let Some(perms) = existing_perms {
            let _ = tmp.as_file().set_permissions(perms);
        } else {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = tmp
                    .as_file()
                    .set_permissions(fs::Permissions::from_mode(0o600));
            }
        }
        tmp.write_all(serialized.as_bytes())?;
        tmp.write_all(b"\n")?;
        tmp.as_file().sync_all()?;

        // Optimistic concurrency check: if a live T3 Code server modified `settings.json` between
        // our read and rename, retry cleanly so no concurrent T3 write is lost!
        let current_raw = if target_path.is_file() {
            fs::read_to_string(&target_path).ok()
        } else {
            None
        };
        if current_raw != initial_raw && attempt < 4 {
            std::thread::sleep(Duration::from_millis(25));
            continue;
        }

        tmp.persist(&target_path)
            .map_err(|e| anyhow::anyhow!("persisting {}: {}", target_path.display(), e.error))?;

        seeded_all.insert(project_id.as_str().to_string(), newly_seeded);
        let _ = save_seeded_keys(paths, &seeded_all);
        return Ok(outcome);
    }

    anyhow::bail!(
        "concurrent modifications to {} prevented clean settings merge after 5 attempts",
        target_path.display()
    )
}
