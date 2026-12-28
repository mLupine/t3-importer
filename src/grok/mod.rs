pub mod artifacts;
pub mod jsonl;

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use serde_json::Value;

use crate::claude::jsonl::NoImportableTurnsError;
use crate::claude::path_guard::{
    canonicalize_clean, deterministic_file_mtime, has_no_symlink_chain, is_regular_non_symlink_dir,
    is_regular_non_symlink_file,
};
use crate::grok::artifacts::{
    check_owner_uid, collect_grok_project_settings, collect_grok_sidecar_artifacts,
    normalize_grok_model_selection, read_bounded_bytes,
};
use crate::grok::jsonl::{
    extract_event_timestamp, parse_grok_updates, probe_grok_file_session_key,
};
use crate::model::{
    CanonicalItem, CanonicalSession, CanonicalSubagent, DiscoveredSession, EntrypointKind,
    ItemStatus, NativeSessionId, RuntimeMode, SourceKind,
};

const MAX_SUBAGENT_DEPTH: usize = 8;
const MAX_SUMMARY_BYTES: u64 = 4 * 1024 * 1024;
const MAX_SUBAGENT_META_BYTES: u64 = 4 * 1024 * 1024;
const MAX_USAGE_JSON_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Clone)]
pub struct GrokSourceConfig {
    pub raw_grok_home: PathBuf,
    pub grok_home: PathBuf,
    pub sessions_dir: PathBuf,
    catalog_cache: Arc<Mutex<Option<Arc<GrokCatalog>>>>,
}

impl std::fmt::Debug for GrokSourceConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrokSourceConfig")
            .field("raw_grok_home", &self.raw_grok_home)
            .field("grok_home", &self.grok_home)
            .field("sessions_dir", &self.sessions_dir)
            .finish()
    }
}

impl GrokSourceConfig {
    pub fn default_paths() -> Result<Self> {
        if let Ok(env_home) = std::env::var("GROK_HOME") {
            let trimmed = env_home.trim();
            if !trimmed.is_empty() {
                return Ok(Self::from_grok_home(PathBuf::from(trimmed)));
            }
        }
        let home = dirs::home_dir().context("cannot determine home directory")?;
        Ok(Self::from_grok_home(home.join(".grok")))
    }

    pub fn from_grok_home(raw_dir: PathBuf) -> Self {
        let raw_abs = if raw_dir.is_absolute() {
            raw_dir
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(&raw_dir))
                .unwrap_or(raw_dir)
        };
        let base_dir = canonicalize_clean(&raw_abs).unwrap_or_else(|_| raw_abs.clone());
        let sessions_dir = base_dir.join("sessions");
        Self {
            raw_grok_home: raw_abs,
            grok_home: base_dir,
            sessions_dir,
            catalog_cache: Arc::new(Mutex::new(None)),
        }
    }

    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.catalog_cache.lock() {
            *guard = None;
        }
    }

    fn catalog(&self) -> Result<Arc<GrokCatalog>> {
        if let Ok(guard) = self.catalog_cache.lock()
            && let Some(ref cached) = *guard
        {
            return Ok(Arc::clone(cached));
        }
        let built = Arc::new(build_grok_catalog(self)?);
        if let Ok(mut guard) = self.catalog_cache.lock() {
            *guard = Some(Arc::clone(&built));
        }
        Ok(built)
    }
}

#[derive(Debug, Clone)]
struct GrokSummaryMeta {
    session_id: String,
    cwd: Option<PathBuf>,
    title: Option<String>,
    created_at: Option<DateTime<Utc>>,
    updated_at: Option<DateTime<Utc>>,
    current_model_id: Option<String>,
    reasoning_effort: Option<String>,
    head_branch: Option<String>,
    git_root_dir: Option<PathBuf>,
    session_kind: Option<String>,
    agent_name: Option<String>,
    request_id: Option<String>,
    parent_session_id: Option<String>,
    context_window: Option<u64>,
}

#[derive(Debug, Clone)]
struct GrokSubagentMetaFile {
    subagent_type: Option<String>,
    description: Option<String>,
    prompt: Option<String>,
    output: Option<String>,
}

#[derive(Debug, Clone)]
struct GrokSessionEntry {
    session_id: NativeSessionId,
    session_dir: PathBuf,
    updates_path: PathBuf,
    project_slug: String,
    summary: GrokSummaryMeta,
    subagent_metas: HashMap<String, GrokSubagentMetaFile>,
    has_importable_turns: bool,
    is_t3_originated: bool,
    file_bytes: u64,
    tool_call_count: usize,
    modified_at: Option<DateTime<Utc>>,
}

#[derive(Debug)]
struct GrokCatalog {
    entries: HashMap<String, GrokSessionEntry>,
    /// Maps child_session_id -> parent_session_id for children claimed by an importable parent.
    claimed_child_to_parent: HashMap<String, String>,
    /// Maps parent_session_id -> ordered list of child_session_ids.
    parent_to_children: HashMap<String, Vec<String>>,
}

pub fn discover_sessions(cfg: &GrokSourceConfig) -> Result<Vec<DiscoveredSession>> {
    let catalog = cfg.catalog()?;
    let mut out = Vec::new();

    for entry in catalog.entries.values() {
        if !entry.has_importable_turns {
            continue;
        }
        // Exclude children claimed by an importable parent (they are embedded as child subagent
        // threads under the parent). Orphans / empty-parent children / cycles are NOT in
        // `claimed_child_to_parent`, so they are automatically promoted to top-level discovery.
        if catalog
            .claimed_child_to_parent
            .contains_key(entry.session_id.as_str())
        {
            continue;
        }

        let entrypoint = if entry.is_t3_originated {
            EntrypointKind::T3Code
        } else {
            match entry.summary.session_kind.as_deref() {
                Some("headless") => EntrypointKind::Cli,
                Some(other) if !other.is_empty() => EntrypointKind::Other(other.to_string()),
                _ => EntrypointKind::Cli,
            }
        };

        let subagent_count = catalog
            .parent_to_children
            .get(entry.session_id.as_str())
            .map(Vec::len)
            .unwrap_or(0);

        out.push(DiscoveredSession {
            source: SourceKind::GrokBuild,
            native_session_id: entry.session_id.clone(),
            transcript_path: entry.updates_path.clone(),
            project_slug: entry.project_slug.clone(),
            cwd: entry.summary.cwd.clone(),
            title: entry.summary.title.clone(),
            entrypoint,
            is_external_mirror: false,
            file_bytes: entry.file_bytes,
            modified_at: entry.modified_at,
            subagent_count,
            tool_result_count: entry.tool_call_count,
        });
    }

    out.sort_by(|a, b| {
        b.modified_at
            .cmp(&a.modified_at)
            .then_with(|| a.native_session_id.cmp(&b.native_session_id))
    });
    Ok(out)
}

pub fn load_session_by_id(
    cfg: &GrokSourceConfig,
    session_id: &NativeSessionId,
) -> Result<CanonicalSession> {
    let catalog = cfg.catalog()?;
    let Some(entry) = catalog.entries.get(session_id.as_str()) else {
        bail!("Grok Build session `{session_id}` not found");
    };
    let mut visited = HashSet::new();
    load_catalog_entry(cfg, &catalog, entry, 0, &mut visited, None)
}

pub fn load_session_from_path(
    cfg: &GrokSourceConfig,
    transcript_path: &Path,
) -> Result<CanonicalSession> {
    let abs_path = if transcript_path.is_absolute() {
        transcript_path.to_path_buf()
    } else {
        std::env::current_dir()
            .context("cannot resolve current directory")?
            .join(transcript_path)
    };
    if !is_regular_non_symlink_file(&abs_path) {
        bail!(
            "refusing to read symlinked or non-regular Grok Build transcript: {}",
            transcript_path.display()
        );
    }

    // Check symlink containment on the UNCANONICALIZED absolute path BEFORE canonicalizing,
    // anchored at `grok_home` (both raw and canonical forms) so symlinked `grok_home`,
    // `sessions/`, `<proj>`, or `<sid>` are always rejected via `--file`.
    for anchor in [&cfg.raw_grok_home, &cfg.grok_home] {
        if abs_path.starts_with(anchor)
            && (!is_regular_non_symlink_dir(anchor) || !has_no_symlink_chain(anchor, &abs_path))
        {
            bail!(
                "refusing Grok Build transcript with symlink in session chain: {}",
                transcript_path.display()
            );
        }
    }

    // Even for standalone paths outside `grok_home`, reject a symlinked enclosing `<sid>` dir
    // (or symlinked `<proj>` dir when `<sid>` holds a session `summary.json`).
    if let Some(parent_dir) = abs_path.parent() {
        if fs::symlink_metadata(parent_dir).is_ok_and(|m| m.file_type().is_symlink()) {
            bail!(
                "refusing Grok Build transcript inside symlinked session directory: {}",
                transcript_path.display()
            );
        }
        if parent_dir.join("summary.json").exists()
            && let Some(proj_dir) = parent_dir.parent()
            && fs::symlink_metadata(proj_dir).is_ok_and(|m| m.file_type().is_symlink())
        {
            bail!(
                "refusing Grok Build transcript inside symlinked project directory: {}",
                transcript_path.display()
            );
        }
    }

    let canon_file = canonicalize_clean(&abs_path)
        .with_context(|| format!("failed to canonicalize {}", transcript_path.display()))?;

    // Check if the path lives inside `<grok_home>/sessions/<proj>/<sid>/updates.jsonl`.
    if is_regular_non_symlink_dir(&cfg.raw_grok_home)
        && is_regular_non_symlink_dir(&cfg.sessions_dir)
        && let Ok(canon_sessions) = canonicalize_clean(&cfg.sessions_dir)
        && canon_file.starts_with(&canon_sessions)
    {
        if !has_no_symlink_chain(&canon_sessions, &canon_file) {
            bail!(
                "refusing Grok Build transcript with symlink in session chain: {}",
                transcript_path.display()
            );
        }
        let catalog = cfg.catalog()?;
        if let Some(entry) = catalog
            .entries
            .values()
            .find(|e| canonicalize_clean(&e.updates_path).ok().as_ref() == Some(&canon_file))
        {
            let mut visited = HashSet::new();
            return load_catalog_entry(cfg, &catalog, entry, 0, &mut visited, None);
        }
    }

    // Standalone `--file` mode (e.g. a copied `updates.jsonl` or a session directory outside
    // `grok_home`): reject symlinked parent dir if it looks like a session dir with `summary.json`.
    let parent_dir = abs_path.parent();
    let safe_session_dir = parent_dir
        .filter(|d| is_regular_non_symlink_dir(d) && check_owner_uid(d, &abs_path))
        .and_then(|d| {
            if is_regular_non_symlink_file(&d.join("summary.json")) {
                canonicalize_clean(d).ok()
            } else {
                None
            }
        });

    let summary = safe_session_dir
        .as_deref()
        .and_then(|d| read_summary_json(d).ok())
        .unwrap_or_else(|| {
            let sid = probe_grok_file_session_key(&canon_file).unwrap_or_else(|| {
                canon_file
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("grok-session")
                    .to_string()
            });
            GrokSummaryMeta {
                session_id: sid,
                cwd: None,
                title: None,
                created_at: None,
                updated_at: None,
                current_model_id: None,
                reasoning_effort: None,
                head_branch: None,
                git_root_dir: None,
                session_kind: None,
                agent_name: None,
                request_id: None,
                parent_session_id: None,
                context_window: None,
            }
        });

    let native_session_id = NativeSessionId::new(summary.session_id.clone()).or_else(|_| {
        probe_grok_file_session_key(&canon_file)
            .ok_or_else(|| anyhow::anyhow!("missing sessionId in {}", canon_file.display()))
            .and_then(|s| Ok(NativeSessionId::new(s)?))
    })?;

    let fallback_ts = summary
        .created_at
        .unwrap_or_else(|| deterministic_file_mtime(&canon_file));
    let default_model = normalize_grok_model_selection(
        summary.current_model_id.as_deref(),
        summary.reasoning_effort.as_deref(),
    );
    let parsed = parse_grok_updates(
        &canon_file,
        safe_session_dir.as_deref(),
        &default_model,
        summary.reasoning_effort.as_deref(),
        fallback_ts,
        summary.context_window,
    )?;

    if parsed.turns.is_empty() {
        return Err(NoImportableTurnsError(canon_file).into());
    }

    let mut warnings = parsed.warnings;
    let cwd = summary
        .cwd
        .clone()
        .or_else(|| infer_cwd_from_parent_dir(safe_session_dir.as_deref()))
        .unwrap_or_else(|| cfg.grok_home.join("unknown-workspace"));

    let (project_root, worktree_path, git_branch) = resolve_project_and_git(
        &cwd,
        summary.git_root_dir.as_deref(),
        summary.head_branch.as_deref(),
    );
    let project_title = project_root
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown-workspace")
        .to_string();

    let model_selection = normalize_grok_model_selection(
        parsed
            .latest_model
            .as_deref()
            .or(summary.current_model_id.as_deref()),
        summary.reasoning_effort.as_deref(),
    );

    let (title, has_explicit_title) = resolve_session_title(
        summary.title.as_deref(),
        &parsed.turns,
        native_session_id.as_str(),
    );
    let created_at = summary
        .created_at
        .or(parsed.first_timestamp)
        .unwrap_or(fallback_ts);
    let updated_at = summary
        .updated_at
        .or(parsed.last_timestamp)
        .unwrap_or(created_at)
        .max(created_at);

    let sidecar_artifacts = safe_session_dir
        .as_deref()
        .map(|d| collect_grok_sidecar_artifacts(d, &mut warnings))
        .unwrap_or_default();
    let project_settings = if is_regular_non_symlink_dir(&cfg.raw_grok_home) {
        collect_grok_project_settings(
            &cfg.grok_home,
            &project_root,
            worktree_path.as_deref(),
            &mut warnings,
        )
    } else {
        None
    };
    let total_cost_usd =
        read_usage_cost_usd(safe_session_dir.as_deref(), parsed.total_cost_usd_ticks);

    let entrypoint = if parsed.is_t3_originated
        || summary
            .request_id
            .as_deref()
            .is_some_and(|r| r.starts_with("t3-"))
    {
        EntrypointKind::T3Code
    } else {
        EntrypointKind::Cli
    };

    Ok(CanonicalSession {
        source: SourceKind::GrokBuild,
        native_session_id,
        transcript_path: canon_file,
        project_root,
        project_title,
        worktree_path,
        git_branch,
        title,
        has_explicit_title,
        entrypoint,
        is_external_mirror: false,
        runtime_mode: RuntimeMode::ApprovalRequired,
        interaction_mode: parsed.interaction_mode,
        model_selection,
        created_at,
        updated_at,
        archived_at: None,
        pull_requests: Vec::new(),
        latest_context_usage: parsed.latest_context_usage,
        total_cost_usd,
        forked_from_session_id: summary
            .parent_session_id
            .as_deref()
            .and_then(|s| NativeSessionId::new(s).ok()),
        turns: parsed.turns,
        sidecar_artifacts,
        project_settings,
        warnings,
    })
}

fn load_catalog_entry(
    cfg: &GrokSourceConfig,
    catalog: &GrokCatalog,
    entry: &GrokSessionEntry,
    depth: usize,
    visited: &mut HashSet<String>,
    parent_override_cwd: Option<&Path>,
) -> Result<CanonicalSession> {
    if !visited.insert(entry.session_id.as_str().to_string()) {
        bail!(
            "cycle detected while loading Grok Build session `{}`",
            entry.session_id
        );
    }

    let fallback_ts = entry
        .summary
        .created_at
        .or(entry.modified_at)
        .unwrap_or_else(Utc::now);
    let default_model = normalize_grok_model_selection(
        entry.summary.current_model_id.as_deref(),
        entry.summary.reasoning_effort.as_deref(),
    );

    let mut parsed = parse_grok_updates(
        &entry.updates_path,
        Some(&entry.session_dir),
        &default_model,
        entry.summary.reasoning_effort.as_deref(),
        fallback_ts,
        entry.summary.context_window,
    )?;

    if parsed.turns.is_empty() {
        return Err(NoImportableTurnsError(entry.updates_path.clone()).into());
    }

    let mut warnings = std::mem::take(&mut parsed.warnings);

    // Attach child subagent sessions (bounded by MAX_SUBAGENT_DEPTH, deduplicated per parent,
    // propagating child warnings).
    let mut attached_children: HashSet<String> = HashSet::new();
    let child_ids_from_catalog = catalog
        .parent_to_children
        .get(entry.session_id.as_str())
        .cloned()
        .unwrap_or_default();

    let cwd = entry
        .summary
        .cwd
        .clone()
        .or_else(|| parent_override_cwd.map(Path::to_path_buf))
        .or_else(|| infer_cwd_from_parent_dir(Some(&entry.session_dir)))
        .unwrap_or_else(|| cfg.grok_home.join("unknown-workspace"));

    // 1. Hydrate subagent items that were emitted inline during `updates.jsonl`.
    // Only embed a child session if the validated catalog assigned that child exclusively to THIS
    // parent (preventing cycles, duplicate multi-parent imports, and depth > MAX_SUBAGENT_DEPTH churn).
    for sref in &parsed.subagent_refs {
        if !attached_children.insert(sref.child_session_id.clone()) {
            continue;
        }
        let meta_file = entry.subagent_metas.get(&sref.child_session_id);
        let claimed_by_us = catalog
            .claimed_child_to_parent
            .get(&sref.child_session_id)
            .map(String::as_str)
            == Some(entry.session_id.as_str());
        let child_session = if claimed_by_us
            && depth < MAX_SUBAGENT_DEPTH
            && let Some(child_entry) = catalog.entries.get(&sref.child_session_id)
            && !visited.contains(child_entry.session_id.as_str())
        {
            match load_catalog_entry(cfg, catalog, child_entry, depth + 1, visited, Some(&cwd)) {
                Ok(mut cs) => {
                    for w in cs.warnings.drain(..) {
                        warnings.push(format!("subagent `{}`: {w}", sref.child_session_id));
                    }
                    Some(Box::new(cs))
                }
                Err(err) if err.downcast_ref::<NoImportableTurnsError>().is_some() => None,
                Err(err) => {
                    warnings.push(format!(
                        "failed to load Grok Build subagent `{}`: {err}",
                        sref.child_session_id
                    ));
                    None
                }
            }
        } else {
            None
        };

        if let Some(CanonicalItem::Subagent(sa)) = parsed
            .turns
            .get_mut(sref.turn_index)
            .and_then(|t| t.items.get_mut(sref.item_index))
        {
            if let Some(mf) = meta_file {
                if sa.prompt.is_empty()
                    && let Some(ref p) = mf.prompt
                {
                    sa.prompt = p.clone();
                }
                if sa.result.is_none()
                    && let Some(ref o) = mf.output
                {
                    sa.result = Some(o.clone());
                }
                if sa.agent_type.is_none() {
                    sa.agent_type = mf.subagent_type.clone();
                }
                if sa.title.starts_with("Subagent ")
                    && let Some(ref d) = mf.description
                {
                    sa.title = d.clone();
                }
            }
            if let Some(ref cs) = child_session {
                sa.model = Some(cs.model_selection.model.clone());
                if sa.prompt.is_empty()
                    && let Some(first_turn) = cs.turns.first()
                {
                    sa.prompt = first_turn.user_text.clone();
                }
            }
            sa.child_session = child_session;
        }
    }

    // 2. Attach any child sessions discovered via `subagents/` or `parent_session_id` that
    // didn't have a `subagent_spawned` event in `updates.jsonl` to the matching/last turn.
    for child_id in child_ids_from_catalog {
        if !attached_children.insert(child_id.clone()) {
            continue;
        }
        let Some(child_entry) = catalog.entries.get(&child_id) else {
            continue;
        };
        if depth >= MAX_SUBAGENT_DEPTH || visited.contains(child_entry.session_id.as_str()) {
            continue;
        }
        let meta_file = entry.subagent_metas.get(&child_id);
        let child_session =
            match load_catalog_entry(cfg, catalog, child_entry, depth + 1, visited, Some(&cwd)) {
                Ok(mut cs) => {
                    for w in cs.warnings.drain(..) {
                        warnings.push(format!("subagent `{child_id}`: {w}"));
                    }
                    cs
                }
                Err(err) if err.downcast_ref::<NoImportableTurnsError>().is_some() => continue,
                Err(err) => {
                    warnings.push(format!(
                        "failed to load Grok Build subagent `{child_id}`: {err}"
                    ));
                    continue;
                }
            };

        let target_turn_idx = parsed
            .turns
            .iter()
            .rposition(|t| t.started_at <= child_session.created_at)
            .unwrap_or(parsed.turns.len() - 1);
        let title = meta_file
            .and_then(|m| m.description.clone())
            .or_else(|| Some(child_session.title.clone()))
            .unwrap_or_else(|| format!("Subagent {child_id}"));
        let prompt = meta_file
            .and_then(|m| m.prompt.clone())
            .or_else(|| child_session.turns.first().map(|t| t.user_text.clone()))
            .unwrap_or_default();
        let result = meta_file.and_then(|m| m.output.clone());
        let agent_type = meta_file
            .and_then(|m| m.subagent_type.clone())
            .or_else(|| child_entry.summary.agent_name.clone());
        let sa_status = if result.is_some() {
            ItemStatus::Completed
        } else {
            ItemStatus::Interrupted
        };
        let started_at = child_session.created_at;
        let completed_at = child_session.updated_at;
        let model = Some(child_session.model_selection.model.clone());

        parsed.turns[target_turn_idx]
            .items
            .push(CanonicalItem::Subagent(CanonicalSubagent {
                native_agent_id: child_id,
                tool_use_id: None,
                title,
                agent_type,
                model,
                prompt,
                result,
                attachments: Vec::new(),
                status: sa_status,
                started_at,
                completed_at,
                child_session: Some(Box::new(child_session)),
            }));
    }

    let (project_root, worktree_path, git_branch) = resolve_project_and_git(
        &cwd,
        entry.summary.git_root_dir.as_deref(),
        entry.summary.head_branch.as_deref(),
    );
    let project_title = project_root
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown-workspace")
        .to_string();

    let model_selection = normalize_grok_model_selection(
        parsed
            .latest_model
            .as_deref()
            .or(entry.summary.current_model_id.as_deref()),
        entry.summary.reasoning_effort.as_deref(),
    );
    let (title, has_explicit_title) = resolve_session_title(
        entry.summary.title.as_deref(),
        &parsed.turns,
        entry.session_id.as_str(),
    );

    let created_at = entry
        .summary
        .created_at
        .or(parsed.first_timestamp)
        .unwrap_or(fallback_ts);
    let updated_at = entry
        .summary
        .updated_at
        .or(parsed.last_timestamp)
        .unwrap_or(created_at)
        .max(created_at);

    let sidecar_artifacts = collect_grok_sidecar_artifacts(&entry.session_dir, &mut warnings);
    let project_settings = if is_regular_non_symlink_dir(&cfg.raw_grok_home) {
        collect_grok_project_settings(
            &cfg.grok_home,
            &project_root,
            worktree_path.as_deref(),
            &mut warnings,
        )
    } else {
        None
    };
    let total_cost_usd = read_usage_cost_usd(Some(&entry.session_dir), parsed.total_cost_usd_ticks);

    let entrypoint = if entry.is_t3_originated || parsed.is_t3_originated {
        EntrypointKind::T3Code
    } else {
        EntrypointKind::Cli
    };

    Ok(CanonicalSession {
        source: SourceKind::GrokBuild,
        native_session_id: entry.session_id.clone(),
        transcript_path: entry.updates_path.clone(),
        project_root,
        project_title,
        worktree_path,
        git_branch,
        title,
        has_explicit_title,
        entrypoint,
        is_external_mirror: false,
        runtime_mode: RuntimeMode::ApprovalRequired,
        interaction_mode: parsed.interaction_mode,
        model_selection,
        created_at,
        updated_at,
        archived_at: None,
        pull_requests: Vec::new(),
        latest_context_usage: parsed.latest_context_usage,
        total_cost_usd,
        forked_from_session_id: entry
            .summary
            .parent_session_id
            .as_deref()
            .and_then(|s| NativeSessionId::new(s).ok()),
        turns: parsed.turns,
        sidecar_artifacts,
        project_settings,
        warnings,
    })
}

fn build_grok_catalog(cfg: &GrokSourceConfig) -> Result<GrokCatalog> {
    let mut entries: HashMap<String, GrokSessionEntry> = HashMap::new();
    let mut raw_parent_links: HashMap<String, Vec<String>> = HashMap::new();

    if !is_regular_non_symlink_dir(&cfg.raw_grok_home)
        || !is_regular_non_symlink_dir(&cfg.sessions_dir)
        || !check_owner_uid(&cfg.sessions_dir, &cfg.grok_home)
    {
        return Ok(GrokCatalog {
            entries,
            claimed_child_to_parent: HashMap::new(),
            parent_to_children: HashMap::new(),
        });
    }

    let Ok(proj_dirs) = fs::read_dir(&cfg.sessions_dir) else {
        return Ok(GrokCatalog {
            entries,
            claimed_child_to_parent: HashMap::new(),
            parent_to_children: HashMap::new(),
        });
    };

    for proj_entry in proj_dirs.flatten() {
        let proj_path = proj_entry.path();
        if !is_regular_non_symlink_dir(&proj_path)
            || !check_owner_uid(&proj_path, &cfg.sessions_dir)
        {
            continue;
        }
        let proj_slug = proj_entry.file_name().to_string_lossy().to_string();
        let decoded_proj_cwd = percent_decode_path(&proj_slug);

        let Ok(sess_dirs) = fs::read_dir(&proj_path) else {
            continue;
        };
        for sess_entry in sess_dirs.flatten() {
            let sess_dir = sess_entry.path();
            if !is_regular_non_symlink_dir(&sess_dir)
                || !has_no_symlink_chain(&cfg.sessions_dir, &sess_dir)
                || !check_owner_uid(&sess_dir, &cfg.sessions_dir)
            {
                continue;
            }
            let dir_name = sess_entry.file_name().to_string_lossy().to_string();
            let updates_path = sess_dir.join("updates.jsonl");
            if !is_regular_non_symlink_file(&updates_path)
                || !has_no_symlink_chain(&sess_dir, &updates_path)
                || !check_owner_uid(&updates_path, &sess_dir)
            {
                continue;
            }

            let mut summary = read_summary_json(&sess_dir).unwrap_or_else(|_| GrokSummaryMeta {
                session_id: dir_name.clone(),
                cwd: None,
                title: None,
                created_at: None,
                updated_at: None,
                current_model_id: None,
                reasoning_effort: None,
                head_branch: None,
                git_root_dir: None,
                session_kind: None,
                agent_name: None,
                request_id: None,
                parent_session_id: None,
                context_window: None,
            });
            if summary.cwd.is_none() {
                summary.cwd = decoded_proj_cwd.clone();
            }

            let sid_str = if summary.session_id.trim().is_empty() {
                dir_name
            } else {
                summary.session_id.clone()
            };
            let Ok(native_session_id) = NativeSessionId::new(sid_str.clone()) else {
                continue;
            };

            let probe = probe_updates_fast(&updates_path);
            let subagent_metas = read_subagent_meta_files(&sess_dir);
            let events_t3 = check_events_for_t3_marker(&sess_dir);
            let is_t3_originated = probe.is_t3_originated
                || events_t3
                || summary
                    .request_id
                    .as_deref()
                    .is_some_and(|r| r.starts_with("t3-"));

            let file_bytes = fs::symlink_metadata(&updates_path)
                .map(|m| m.len())
                .unwrap_or(0);
            let modified_at = summary
                .updated_at
                .or(probe.last_timestamp)
                .or_else(|| Some(deterministic_file_mtime(&updates_path)));

            // Collect candidate child links from `subagents/` dir and `subagent_spawned` events.
            let mut child_ids: Vec<String> = Vec::new();
            let mut child_seen: HashSet<String> = HashSet::new();
            for cid in probe.spawned_child_ids {
                if cid != sid_str && child_seen.insert(cid.clone()) {
                    child_ids.push(cid);
                }
            }
            let mut meta_keys: Vec<String> = subagent_metas.keys().cloned().collect();
            meta_keys.sort();
            for cid in meta_keys {
                if cid != sid_str && child_seen.insert(cid.clone()) {
                    child_ids.push(cid);
                }
            }
            if !child_ids.is_empty() {
                raw_parent_links
                    .entry(sid_str.clone())
                    .or_default()
                    .extend(child_ids);
            }

            // Also record child->parent when child's summary declares `parent_session_id` and
            // `session_kind` indicates a subagent (`subagent` / `subagent_fork`).
            if let Some(ref pid) = summary.parent_session_id
                && pid != &sid_str
                && matches!(
                    summary.session_kind.as_deref(),
                    Some("subagent" | "subagent_fork")
                )
            {
                let vec = raw_parent_links.entry(pid.clone()).or_default();
                if !vec.contains(&sid_str) {
                    vec.push(sid_str.clone());
                }
            }

            entries.entry(sid_str).or_insert(GrokSessionEntry {
                session_id: native_session_id,
                session_dir: sess_dir,
                updates_path,
                project_slug: proj_slug.clone(),
                summary,
                subagent_metas,
                has_importable_turns: probe.has_importable_turns,
                is_t3_originated,
                file_bytes,
                tool_call_count: probe.tool_call_count,
                modified_at,
            });
        }
    }

    // Build validated parent->child graph:
    // - For any session that has candidate children, verify `has_importable_turns` using the real
    //   parser so probe and parser can NEVER disagree (preventing a 0-turn parent from claiming
    //   a child and causing the child to vanish).
    // - Only claim a child if its parent exists AND has importable turns.
    // - Reject self-parenting, cycles, and depth > MAX_SUBAGENT_DEPTH (promoting those children
    //   to top-level sessions so nothing is ever silently dropped!).
    let mut candidate_child_to_parent: HashMap<String, String> = HashMap::new();
    let mut sorted_parents: Vec<String> = raw_parent_links.keys().cloned().collect();
    sorted_parents.sort();

    for pid in &sorted_parents {
        if let Some(parent_entry) = entries.get_mut(pid)
            && parent_entry.has_importable_turns
        {
            let fallback_ts = parent_entry
                .summary
                .created_at
                .or(parent_entry.modified_at)
                .unwrap_or_else(Utc::now);
            let default_model = normalize_grok_model_selection(
                parent_entry.summary.current_model_id.as_deref(),
                parent_entry.summary.reasoning_effort.as_deref(),
            );
            let really_has_turns = parse_grok_updates(
                &parent_entry.updates_path,
                None,
                &default_model,
                parent_entry.summary.reasoning_effort.as_deref(),
                fallback_ts,
                parent_entry.summary.context_window,
            )
            .map(|p| !p.turns.is_empty())
            .unwrap_or(false);
            parent_entry.has_importable_turns = really_has_turns;
        }
    }

    for pid in sorted_parents {
        let Some(parent_entry) = entries.get(&pid) else {
            continue;
        };
        if !parent_entry.has_importable_turns {
            continue;
        }
        if let Some(children) = raw_parent_links.get(&pid) {
            for cid in children {
                if cid == &pid {
                    continue;
                }
                if !entries.contains_key(cid) {
                    continue;
                }
                candidate_child_to_parent
                    .entry(cid.clone())
                    .or_insert_with(|| pid.clone());
            }
        }
    }

    let mut claimed_child_to_parent: HashMap<String, String> = HashMap::new();
    let mut parent_to_children: HashMap<String, Vec<String>> = HashMap::new();

    for (cid, pid) in &candidate_child_to_parent {
        if has_parent_cycle_or_excess_depth(cid, &candidate_child_to_parent, MAX_SUBAGENT_DEPTH) {
            continue;
        }
        claimed_child_to_parent.insert(cid.clone(), pid.clone());
        let list = parent_to_children.entry(pid.clone()).or_default();
        if !list.contains(cid) {
            list.push(cid.clone());
        }
    }
    for list in parent_to_children.values_mut() {
        list.sort();
    }

    Ok(GrokCatalog {
        entries,
        claimed_child_to_parent,
        parent_to_children,
    })
}

fn has_parent_cycle_or_excess_depth(
    start_child: &str,
    child_to_parent: &HashMap<String, String>,
    max_depth: usize,
) -> bool {
    let mut seen: HashSet<&str> = HashSet::new();
    seen.insert(start_child);
    let mut cur = start_child;
    let mut depth = 0usize;
    while let Some(parent) = child_to_parent.get(cur) {
        depth += 1;
        if depth > max_depth || !seen.insert(parent.as_str()) {
            return true;
        }
        cur = parent.as_str();
    }
    false
}

struct FastProbe {
    has_importable_turns: bool,
    is_t3_originated: bool,
    tool_call_count: usize,
    spawned_child_ids: Vec<String>,
    last_timestamp: Option<DateTime<Utc>>,
}

fn probe_updates_fast(path: &Path) -> FastProbe {
    let mut out = FastProbe {
        has_importable_turns: false,
        is_t3_originated: false,
        tool_call_count: 0,
        spawned_child_ids: Vec::new(),
        last_timestamp: None,
    };
    let Ok(file) = File::open(path) else {
        return out;
    };
    let mut reader = BufReader::new(file);
    let mut raw_buf: Vec<u8> = Vec::new();
    // Mirror `parse_grok_updates` turn/rewind semantics so probe and parser never disagree:
    // each entry is `(prompt_index, has_non_user_output, has_meaningful_content)`.
    let mut turns: Vec<(u64, bool, bool)> = Vec::new();
    let mut seen_children: HashSet<String> = HashSet::new();

    loop {
        raw_buf.clear();
        match reader.read_until(b'\n', &mut raw_buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let Ok(line) = std::str::from_utf8(&raw_buf) else {
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if let Some(ts) = extract_event_timestamp(&v) {
            out.last_timestamp = Some(ts);
        }
        let Some(upd) = v.pointer("/params/update") else {
            continue;
        };
        let Some(su) = upd.get("sessionUpdate").and_then(Value::as_str) else {
            continue;
        };
        match su {
            "user_message_chunk" => {
                let meta = upd.get("_meta");
                let is_interjection = meta
                    .and_then(|m| m.get("interjection"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let prompt_idx_opt = meta
                    .and_then(|m| m.get("promptIndex"))
                    .and_then(Value::as_u64);
                let has_content = probe_content_non_empty(upd.get("content"));

                if is_interjection {
                    if !has_content {
                        continue;
                    }
                    if let Some(last) = turns.last_mut() {
                        last.1 = true;
                        last.2 = true;
                    } else {
                        turns.push((prompt_idx_opt.unwrap_or(0), false, true));
                    }
                    continue;
                }

                let can_coalesce = turns
                    .last()
                    .is_some_and(|t| !t.1 && prompt_idx_opt.map(|pi| pi == t.0).unwrap_or(true));
                if can_coalesce {
                    if let Some(last) = turns.last_mut()
                        && has_content
                    {
                        last.2 = true;
                    }
                } else {
                    let next_idx = prompt_idx_opt.unwrap_or_else(|| {
                        turns.last().map(|t| t.0.saturating_add(1)).unwrap_or(0)
                    });
                    turns.push((next_idx, false, has_content));
                }
            }
            "agent_message_chunk" | "agent_thought_chunk" => {
                if !probe_content_non_empty(upd.get("content")) {
                    continue;
                }
                if let Some(last) = turns.last_mut() {
                    last.1 = true;
                    last.2 = true;
                } else {
                    turns.push((0, true, true));
                }
            }
            "tool_call" | "tool_call_update" => {
                if su == "tool_call" {
                    out.tool_call_count += 1;
                }
                if let Some(last) = turns.last_mut() {
                    last.1 = true;
                    last.2 = true;
                } else {
                    turns.push((0, true, true));
                }
            }
            "plan" | "auto_compact_completed" | "session_recap" => {
                if let Some(last) = turns.last_mut() {
                    last.1 = true;
                    last.2 = true;
                } else {
                    turns.push((0, true, true));
                }
            }
            "rewind_marker" => {
                let target_idx = upd
                    .get("target_prompt_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                turns.retain(|(pi, _, _)| *pi < target_idx);
            }
            "hook_execution" | "turn_completed" => {
                if upd
                    .get("prompt_id")
                    .and_then(Value::as_str)
                    .is_some_and(|p| p.starts_with("t3-"))
                {
                    out.is_t3_originated = true;
                }
                if su == "turn_completed"
                    && let Some(last) = turns.last_mut()
                {
                    last.1 = true;
                    let has_err = upd.get("error").is_some_and(|e| !e.is_null())
                        || matches!(
                            upd.get("stop_reason").and_then(Value::as_str),
                            Some("error" | "rate_limit" | "failed")
                        );
                    if has_err {
                        last.2 = true;
                    }
                }
            }
            "subagent_spawned" | "subagent_finished" => {
                if let Some(last) = turns.last_mut() {
                    last.1 = true;
                    last.2 = true;
                } else {
                    turns.push((0, true, true));
                }
                if su == "subagent_spawned"
                    && let Some(cid) = upd
                        .get("child_session_id")
                        .or_else(|| upd.get("subagent_id"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    && seen_children.insert(cid.to_string())
                {
                    out.spawned_child_ids.push(cid.to_string());
                }
            }
            _ => {}
        }
    }

    out.has_importable_turns = turns.iter().any(|(_, _, meaningful)| *meaningful);
    out
}

fn probe_content_non_empty(content: Option<&Value>) -> bool {
    let Some(val) = content else {
        return false;
    };
    match val {
        Value::String(s) => !s.trim().is_empty(),
        Value::Object(obj) => {
            if obj.get("type").and_then(Value::as_str) == Some("image") {
                return obj
                    .get("data")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty());
            }
            obj.get("text")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
        }
        Value::Array(arr) => arr.iter().any(|item| probe_content_non_empty(Some(item))),
        _ => false,
    }
}

fn check_events_for_t3_marker(session_dir: &Path) -> bool {
    let events_path = session_dir.join("events.jsonl");
    if !is_regular_non_symlink_file(&events_path)
        || !has_no_symlink_chain(session_dir, &events_path)
        || !check_owner_uid(&events_path, session_dir)
    {
        return false;
    }
    let Ok(file) = File::open(&events_path) else {
        return false;
    };
    let mut reader = BufReader::new(file);
    let mut raw_buf = Vec::new();
    for _ in 0..50 {
        raw_buf.clear();
        match reader.read_until(b'\n', &mut raw_buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if let Ok(line) = std::str::from_utf8(&raw_buf)
            && (line.contains("\"t3-code\"") || line.contains("acp-mcp-bridge"))
        {
            return true;
        }
    }
    false
}

fn read_summary_json(session_dir: &Path) -> Result<GrokSummaryMeta> {
    let path = session_dir.join("summary.json");
    if !is_regular_non_symlink_file(&path)
        || !has_no_symlink_chain(session_dir, &path)
        || !check_owner_uid(&path, session_dir)
    {
        bail!(
            "missing or unsafe summary.json in {}",
            session_dir.display()
        );
    }
    let bytes = read_bounded_bytes(&path, MAX_SUMMARY_BYTES)?;
    let v: Value = serde_json::from_slice(&bytes)?;

    let session_id = v
        .pointer("/info/id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let cwd = v
        .pointer("/info/cwd")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let title = v
        .get("generated_title")
        .or_else(|| v.get("session_summary"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| {
            v.get("session_summary")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
        });
    let created_at = v
        .get("created_at")
        .and_then(Value::as_str)
        .and_then(parse_rfc3339_utc);
    let updated_at = v
        .get("updated_at")
        .or_else(|| v.get("last_active_at"))
        .and_then(Value::as_str)
        .and_then(parse_rfc3339_utc);
    let current_model_id = v
        .get("current_model_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let reasoning_effort = v
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let head_branch = v
        .get("head_branch")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let git_root_dir = v
        .get("git_root_dir")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let session_kind = v
        .get("session_kind")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let agent_name = v
        .get("agent_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let request_id = v
        .get("request_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let parent_session_id = v
        .get("parent_session_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let context_window = v.get("context_window").and_then(Value::as_u64);

    Ok(GrokSummaryMeta {
        session_id,
        cwd,
        title,
        created_at,
        updated_at,
        current_model_id,
        reasoning_effort,
        head_branch,
        git_root_dir,
        session_kind,
        agent_name,
        request_id,
        parent_session_id,
        context_window,
    })
}

fn read_subagent_meta_files(session_dir: &Path) -> HashMap<String, GrokSubagentMetaFile> {
    let mut out = HashMap::new();
    let sub_dir = session_dir.join("subagents");
    if !is_regular_non_symlink_dir(&sub_dir)
        || !has_no_symlink_chain(session_dir, &sub_dir)
        || !check_owner_uid(&sub_dir, session_dir)
    {
        return out;
    }
    let Ok(entries) = fs::read_dir(&sub_dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let cdir = entry.path();
        if !is_regular_non_symlink_dir(&cdir)
            || !has_no_symlink_chain(&sub_dir, &cdir)
            || !check_owner_uid(&cdir, session_dir)
        {
            continue;
        }
        let dir_id = entry.file_name().to_string_lossy().to_string();
        let meta_path = cdir.join("meta.json");
        let output_path = cdir.join("output.json");

        let meta_val = if is_regular_non_symlink_file(&meta_path)
            && has_no_symlink_chain(&cdir, &meta_path)
            && check_owner_uid(&meta_path, session_dir)
        {
            read_bounded_bytes(&meta_path, MAX_SUBAGENT_META_BYTES)
                .ok()
                .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        } else {
            None
        };
        let out_val = if is_regular_non_symlink_file(&output_path)
            && has_no_symlink_chain(&cdir, &output_path)
            && check_owner_uid(&output_path, session_dir)
        {
            read_bounded_bytes(&output_path, MAX_SUBAGENT_META_BYTES)
                .ok()
                .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        } else {
            None
        };

        let child_id = meta_val
            .as_ref()
            .and_then(|v| {
                v.get("child_session_id")
                    .or_else(|| v.get("subagent_id"))
                    .and_then(Value::as_str)
            })
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or(dir_id);

        let subagent_type = meta_val
            .as_ref()
            .and_then(|v| v.get("subagent_type").and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let description = meta_val
            .as_ref()
            .and_then(|v| v.get("description").and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let prompt = meta_val
            .as_ref()
            .and_then(|v| v.get("prompt").and_then(Value::as_str))
            .map(ToString::to_string);
        let output = out_val
            .as_ref()
            .and_then(|v| v.get("output").and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        out.insert(
            child_id,
            GrokSubagentMetaFile {
                subagent_type,
                description,
                prompt,
                output,
            },
        );
    }
    out
}

fn read_usage_cost_usd(session_dir: Option<&Path>, ticks_from_updates: u64) -> Option<String> {
    let mut ticks = ticks_from_updates;
    if let Some(sdir) = session_dir {
        let upath = sdir.join("usage.json");
        if is_regular_non_symlink_file(&upath)
            && has_no_symlink_chain(sdir, &upath)
            && check_owner_uid(&upath, sdir)
            && let Ok(bytes) = read_bounded_bytes(&upath, MAX_USAGE_JSON_BYTES)
            && let Ok(v) = serde_json::from_slice::<Value>(&bytes)
            && let Some(t) = v.pointer("/session/costUsdTicks").and_then(Value::as_u64)
            && t > 0
        {
            ticks = t;
        }
    }
    if ticks == 0 {
        return None;
    }
    // Grok Build `costUsdTicks` is denominated in 1e-10 USD ticks.
    let usd = (ticks as f64) / 10_000_000_000.0;
    Some(format!("{usd:.6}"))
}

fn resolve_project_and_git(
    cwd: &Path,
    summary_git_root: Option<&Path>,
    summary_branch: Option<&str>,
) -> (PathBuf, Option<PathBuf>, Option<String>) {
    let canon_cwd = canonicalize_clean(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let (resolved_root, resolved_wt) =
        crate::claude::jsonl::resolve_project_and_worktree(&canon_cwd);
    if resolved_wt.is_some() || resolved_root != canon_cwd {
        return (
            resolved_root,
            resolved_wt,
            summary_branch.map(ToString::to_string),
        );
    }
    let fallback_root = summary_git_root
        .map(|p| canonicalize_clean(p).unwrap_or_else(|_| p.to_path_buf()))
        .unwrap_or_else(|| canon_cwd.clone());
    let wt_path = if fallback_root != canon_cwd && canon_cwd.starts_with(&fallback_root) {
        None
    } else if fallback_root != canon_cwd {
        Some(canon_cwd)
    } else {
        None
    };
    (
        fallback_root,
        wt_path,
        summary_branch.map(ToString::to_string),
    )
}

fn resolve_session_title(
    explicit: Option<&str>,
    turns: &[crate::model::CanonicalTurn],
    fallback_id: &str,
) -> (String, bool) {
    if let Some(t) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return (truncate_title(t), true);
    }
    for turn in turns {
        let trimmed = turn.user_text.trim();
        if !trimmed.is_empty() && trimmed != "[Continued session]" {
            let first_line = trimmed.lines().next().unwrap_or(trimmed).trim();
            if !first_line.is_empty() {
                return (truncate_title(first_line), false);
            }
        }
    }
    (format!("Grok Build session {fallback_id}"), false)
}

fn truncate_title(raw: &str) -> String {
    let single: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let compact = single.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= 120 {
        compact
    } else {
        let mut s: String = compact.chars().take(117).collect();
        s.push_str("...");
        s
    }
}

fn infer_cwd_from_parent_dir(session_dir: Option<&Path>) -> Option<PathBuf> {
    let proj_dir = session_dir?.parent()?;
    let slug = proj_dir.file_name()?.to_str()?;
    percent_decode_path(slug)
}

fn percent_decode_path(raw: &str) -> Option<PathBuf> {
    if !raw.contains('%') {
        return None;
    }
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = hex_nibble(bytes[i + 1])?;
            let lo = hex_nibble(bytes[i + 2])?;
            let b = (hi << 4) | lo;
            if b == 0 {
                return None;
            }
            out.push(b);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    let decoded = String::from_utf8(out).ok()?;
    let pb = PathBuf::from(&decoded);
    pb.is_absolute().then_some(pb)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_rfc3339_utc(raw: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

pub use crate::grok::jsonl::{
    looks_like_grok_transcript as looks_like_grok_file,
    probe_grok_file_session_key as probe_grok_session_key,
};
