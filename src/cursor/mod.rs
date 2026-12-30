pub mod artifacts;
pub mod jsonl;

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use chrono::{DateTime, TimeZone, Utc};
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;

use crate::claude::jsonl::NoImportableTurnsError;
use crate::claude::path_guard::{
    canonicalize_clean, deterministic_file_mtime, has_no_symlink_chain, is_regular_non_symlink_dir,
    is_regular_non_symlink_file,
};
use crate::cursor::artifacts::{
    check_owner_uid, collect_cursor_project_settings, collect_cursor_sidecar_artifacts,
    is_real_cursor_model, normalize_cursor_model_selection, read_bounded_bytes,
};
use crate::cursor::jsonl::{
    extract_clean_user_query, extract_timestamp_tag, has_t3_origin_marker, parse_cursor_transcript,
    probe_cursor_file_session_key,
};
use crate::model::{
    CanonicalItem, CanonicalSession, CanonicalSubagent, DiscoveredSession, EntrypointKind,
    InteractionMode, ItemStatus, ModelOption, ModelSelection, NativeSessionId, RuntimeMode,
    SourceKind, TokenUsage,
};

const MAX_STATE_JSON_BYTES: u64 = 2 * 1024 * 1024;
const MAX_SLUG_WALK_VISITS: usize = 200;

#[derive(Clone)]
pub struct CursorSourceConfig {
    pub raw_cursor_home: PathBuf,
    pub cursor_home: PathBuf,
    pub projects_dir: PathBuf,
    catalog_cache: Arc<Mutex<Option<Arc<CursorCatalog>>>>,
}

impl std::fmt::Debug for CursorSourceConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CursorSourceConfig")
            .field("raw_cursor_home", &self.raw_cursor_home)
            .field("cursor_home", &self.cursor_home)
            .field("projects_dir", &self.projects_dir)
            .finish()
    }
}

impl CursorSourceConfig {
    pub fn default_paths() -> Result<Self> {
        if let Ok(env_home) = std::env::var("CURSOR_HOME") {
            let trimmed = env_home.trim();
            if !trimmed.is_empty() {
                return Ok(Self::from_cursor_home(PathBuf::from(trimmed)));
            }
        }
        let home = dirs::home_dir().context("cannot determine home directory")?;
        Ok(Self::from_cursor_home(home.join(".cursor")))
    }

    pub fn from_cursor_home(raw_dir: PathBuf) -> Self {
        let raw_abs = if raw_dir.is_absolute() {
            raw_dir
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(&raw_dir))
                .unwrap_or(raw_dir)
        };
        let base_dir = canonicalize_clean(&raw_abs).unwrap_or_else(|_| raw_abs.clone());
        let projects_dir = base_dir.join("projects");
        Self {
            raw_cursor_home: raw_abs,
            cursor_home: base_dir,
            projects_dir,
            catalog_cache: Arc::new(Mutex::new(None)),
        }
    }

    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.catalog_cache.lock() {
            *guard = None;
        }
    }

    fn catalog(&self) -> Result<Arc<CursorCatalog>> {
        if let Ok(guard) = self.catalog_cache.lock()
            && let Some(ref cached) = *guard
        {
            return Ok(Arc::clone(cached));
        }
        let built = Arc::new(build_cursor_catalog(self)?);
        if let Ok(mut guard) = self.catalog_cache.lock() {
            *guard = Some(Arc::clone(&built));
        }
        Ok(built)
    }
}

#[derive(Debug, Clone, Default)]
struct TrackingMeta {
    title: Option<String>,
    model: Option<String>,
    mode: Option<String>,
    updated_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Default)]
struct SdkAgentMeta {
    workspace_ref: Option<PathBuf>,
    name: Option<String>,
    created_at: Option<DateTime<Utc>>,
    updated_at: Option<DateTime<Utc>>,
    model: Option<String>,
    model_options: Vec<ModelOption>,
    usage: Option<TokenUsage>,
}

#[derive(Debug, Clone)]
struct CursorSessionEntry {
    session_id: NativeSessionId,
    project_slug: String,
    project_dir: PathBuf,
    session_dir: Option<PathBuf>,
    transcript_path: PathBuf,
    subagent_paths: Vec<(String, PathBuf)>,
    resolved_cwd: Option<PathBuf>,
    title: Option<String>,
    has_explicit_title: bool,
    model: Option<String>,
    model_options: Vec<ModelOption>,
    usage: Option<TokenUsage>,
    tracking_mode: Option<String>,
    created_at_hint: Option<DateTime<Utc>>,
    updated_at_hint: Option<DateTime<Utc>>,
    has_importable_turns: bool,
    is_t3_originated: bool,
    file_bytes: u64,
    tool_call_count: usize,
    modified_at: Option<DateTime<Utc>>,
}

#[derive(Debug)]
struct CursorCatalog {
    entries: HashMap<String, CursorSessionEntry>,
}

pub fn discover_sessions(cfg: &CursorSourceConfig) -> Result<Vec<DiscoveredSession>> {
    let catalog = cfg.catalog()?;
    let mut out = Vec::new();

    for entry in catalog.entries.values() {
        if !entry.has_importable_turns {
            continue;
        }
        let entrypoint = if entry.is_t3_originated {
            EntrypointKind::T3Code
        } else {
            EntrypointKind::Cli
        };

        out.push(DiscoveredSession {
            source: SourceKind::Cursor,
            native_session_id: entry.session_id.clone(),
            transcript_path: entry.transcript_path.clone(),
            project_slug: entry.project_slug.clone(),
            cwd: entry.resolved_cwd.clone(),
            title: entry.title.clone(),
            entrypoint,
            is_external_mirror: false,
            file_bytes: entry.file_bytes,
            modified_at: entry.modified_at,
            subagent_count: entry.subagent_paths.len(),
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
    cfg: &CursorSourceConfig,
    session_id: &NativeSessionId,
) -> Result<CanonicalSession> {
    let catalog = cfg.catalog()?;
    let Some(entry) = catalog.entries.get(session_id.as_str()) else {
        bail!("Cursor session `{session_id}` not found");
    };
    load_catalog_entry(cfg, entry)
}

pub fn load_session_from_path(
    cfg: &CursorSourceConfig,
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
            "refusing to read symlinked or non-regular Cursor transcript: {}",
            transcript_path.display()
        );
    }

    // Check symlink containment on the UNCANONICALIZED absolute path BEFORE canonicalizing,
    // anchored at `cursor_home` (both raw and canonical forms) so symlinked `cursor_home`,
    // `projects/`, `<proj>`, `agent-transcripts/`, or `<sid>` are always rejected via `--file`.
    for anchor in [&cfg.raw_cursor_home, &cfg.cursor_home] {
        if abs_path.starts_with(anchor)
            && (!is_regular_non_symlink_dir(anchor) || !has_no_symlink_chain(anchor, &abs_path))
        {
            bail!(
                "refusing Cursor transcript with symlink in session chain: {}",
                transcript_path.display()
            );
        }
    }

    // Even for standalone paths outside `cursor_home`, reject symlinked parent directories.
    if let Some(parent_dir) = abs_path.parent()
        && fs::symlink_metadata(parent_dir).is_ok_and(|m| m.file_type().is_symlink())
    {
        bail!(
            "refusing Cursor transcript inside symlinked directory: {}",
            transcript_path.display()
        );
    }

    let canon_file = canonicalize_clean(&abs_path)
        .with_context(|| format!("failed to canonicalize {}", transcript_path.display()))?;

    // Check if the path lives inside `<cursor_home>/projects/<proj>/agent-transcripts/...`.
    if is_regular_non_symlink_dir(&cfg.raw_cursor_home)
        && is_regular_non_symlink_dir(&cfg.projects_dir)
        && let Ok(canon_projects) = canonicalize_clean(&cfg.projects_dir)
        && canon_file.starts_with(&canon_projects)
    {
        if !has_no_symlink_chain(&canon_projects, &canon_file) {
            bail!(
                "refusing Cursor transcript with symlink in session chain: {}",
                transcript_path.display()
            );
        }
        let catalog = cfg.catalog()?;
        if let Some(entry) = catalog
            .entries
            .values()
            .find(|e| canonicalize_clean(&e.transcript_path).ok().as_ref() == Some(&canon_file))
        {
            return load_catalog_entry(cfg, entry);
        }
    }

    // Standalone `--file` mode outside `cursor_home`.
    let sid_str = probe_cursor_file_session_key(&canon_file).ok_or_else(|| {
        anyhow::anyhow!(
            "invalid Cursor transcript filename: {}",
            canon_file.display()
        )
    })?;
    let native_session_id = NativeSessionId::new(sid_str)?;

    let parent_dir = abs_path.parent();
    let safe_session_dir = parent_dir
        .filter(|d| {
            is_regular_non_symlink_dir(d)
                && check_owner_uid(d, &abs_path)
                && d.file_name().and_then(|n| n.to_str()) == Some(native_session_id.as_str())
        })
        .and_then(|d| canonicalize_clean(d).ok());

    let subagent_paths = safe_session_dir
        .as_deref()
        .map(discover_subagent_files)
        .unwrap_or_default();

    let fallback_ts = deterministic_file_mtime(&canon_file);
    let default_model = normalize_cursor_model_selection(None, None);
    let mut parsed = parse_cursor_transcript(&canon_file, None, &default_model, fallback_ts)?;
    if parsed.turns.is_empty() {
        return Err(NoImportableTurnsError(canon_file).into());
    }

    let mut warnings = std::mem::take(&mut parsed.warnings);
    let cwd = infer_cwd_from_observed_paths(&parsed.observed_paths, None)
        .unwrap_or_else(|| cfg.cursor_home.join("unknown-workspace"));

    attach_subagents(
        &mut parsed.turns,
        &parsed.subagent_refs,
        &subagent_paths,
        None,
        &default_model,
        &cwd,
        &mut warnings,
    );

    let (project_root, worktree_path) = resolve_project_and_git(&cwd);
    let project_title = project_root
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown-workspace")
        .to_string();

    let (title, has_explicit_title) =
        resolve_session_title(None, &parsed.turns, native_session_id.as_str());
    let created_at = parsed.first_timestamp.unwrap_or(fallback_ts);
    let updated_at = parsed.last_timestamp.unwrap_or(fallback_ts).max(created_at);

    let sidecar_artifacts = collect_cursor_sidecar_artifacts(
        &cfg.cursor_home,
        None,
        safe_session_dir.as_deref(),
        &parsed.referenced_plan_paths,
        &parsed.referenced_upload_paths,
        &mut warnings,
    );
    let project_settings = if is_regular_non_symlink_dir(&cfg.raw_cursor_home) {
        collect_cursor_project_settings(&cfg.cursor_home, &mut warnings)
    } else {
        None
    };

    let entrypoint = if parsed.is_t3_originated {
        EntrypointKind::T3Code
    } else {
        EntrypointKind::Cli
    };

    Ok(CanonicalSession {
        source: SourceKind::Cursor,
        native_session_id,
        transcript_path: canon_file,
        project_root,
        project_title,
        worktree_path,
        git_branch: None,
        title,
        has_explicit_title,
        entrypoint,
        is_external_mirror: false,
        runtime_mode: RuntimeMode::ApprovalRequired,
        interaction_mode: parsed.interaction_mode,
        model_selection: default_model,
        created_at,
        updated_at,
        archived_at: None,
        pull_requests: parsed.pull_requests,
        latest_context_usage: None,
        total_cost_usd: None,
        forked_from_session_id: None,
        turns: parsed.turns,
        sidecar_artifacts,
        project_settings,
        warnings,
    })
}

fn load_catalog_entry(
    cfg: &CursorSourceConfig,
    entry: &CursorSessionEntry,
) -> Result<CanonicalSession> {
    let fallback_ts = entry
        .created_at_hint
        .or(entry.modified_at)
        .unwrap_or_else(|| deterministic_file_mtime(&entry.transcript_path));

    let model_selection = normalize_cursor_model_selection(
        entry.model.as_deref(),
        (!entry.model_options.is_empty()).then_some(entry.model_options.as_slice()),
    );

    let mut parsed = parse_cursor_transcript(
        &entry.transcript_path,
        Some(&entry.project_dir),
        &model_selection,
        fallback_ts,
    )?;

    if parsed.turns.is_empty() {
        return Err(NoImportableTurnsError(entry.transcript_path.clone()).into());
    }

    let mut warnings = std::mem::take(&mut parsed.warnings);

    let cwd = entry
        .resolved_cwd
        .clone()
        .or_else(|| {
            infer_cwd_from_observed_paths(&parsed.observed_paths, Some(&entry.project_slug))
        })
        .unwrap_or_else(|| fallback_cwd_from_slug(&cfg.cursor_home, &entry.project_slug));

    attach_subagents(
        &mut parsed.turns,
        &parsed.subagent_refs,
        &entry.subagent_paths,
        Some(&entry.project_dir),
        &model_selection,
        &cwd,
        &mut warnings,
    );

    let (project_root, worktree_path) = resolve_project_and_git(&cwd);
    let project_title = project_root
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown-workspace")
        .to_string();

    let explicit_title = entry
        .has_explicit_title
        .then_some(entry.title.as_deref())
        .flatten();
    let (title, has_explicit_title) =
        resolve_session_title(explicit_title, &parsed.turns, entry.session_id.as_str());

    let interaction_mode = if parsed.interaction_mode == InteractionMode::Plan
        || entry
            .tracking_mode
            .as_deref()
            .is_some_and(|m| m.eq_ignore_ascii_case("plan"))
    {
        InteractionMode::Plan
    } else {
        InteractionMode::Default
    };

    let created_at = entry
        .created_at_hint
        .or(parsed.first_timestamp)
        .unwrap_or(fallback_ts);
    let updated_at = entry
        .updated_at_hint
        .or(parsed.last_timestamp)
        .or(entry.modified_at)
        .unwrap_or(created_at)
        .max(created_at);

    let sidecar_artifacts = collect_cursor_sidecar_artifacts(
        &cfg.cursor_home,
        Some(&entry.project_dir),
        entry.session_dir.as_deref(),
        &parsed.referenced_plan_paths,
        &parsed.referenced_upload_paths,
        &mut warnings,
    );

    let project_settings = if is_regular_non_symlink_dir(&cfg.raw_cursor_home) {
        collect_cursor_project_settings(&cfg.cursor_home, &mut warnings)
    } else {
        None
    };

    let entrypoint = if entry.is_t3_originated || parsed.is_t3_originated {
        EntrypointKind::T3Code
    } else {
        EntrypointKind::Cli
    };

    Ok(CanonicalSession {
        source: SourceKind::Cursor,
        native_session_id: entry.session_id.clone(),
        transcript_path: entry.transcript_path.clone(),
        project_root,
        project_title,
        worktree_path,
        git_branch: None,
        title,
        has_explicit_title,
        entrypoint,
        is_external_mirror: false,
        runtime_mode: RuntimeMode::ApprovalRequired,
        interaction_mode,
        model_selection,
        created_at,
        updated_at,
        archived_at: None,
        pull_requests: parsed.pull_requests,
        latest_context_usage: entry.usage.clone(),
        total_cost_usd: None,
        forked_from_session_id: None,
        turns: parsed.turns,
        sidecar_artifacts,
        project_settings,
        warnings,
    })
}

#[allow(clippy::too_many_arguments)]
fn attach_subagents(
    turns: &mut [crate::model::CanonicalTurn],
    subagent_refs: &[jsonl::CursorSubagentCallRef],
    subagent_paths: &[(String, PathBuf)],
    project_dir: Option<&Path>,
    parent_model: &ModelSelection,
    parent_cwd: &Path,
    warnings: &mut Vec<String>,
) {
    if subagent_paths.is_empty() || turns.is_empty() {
        return;
    }

    let (project_root, worktree_path) = resolve_project_and_git(parent_cwd);
    let project_title = project_root
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown-workspace")
        .to_string();

    struct LoadedChild {
        child_id: String,
        normalized_prompt: String,
        final_assistant_text: Option<String>,
        session: CanonicalSession,
    }

    let mut loaded_children: Vec<LoadedChild> = Vec::new();
    for (child_id, child_path) in subagent_paths {
        let Ok(native_child_id) = NativeSessionId::new(child_id.clone()) else {
            continue;
        };
        let child_mtime = deterministic_file_mtime(child_path);
        let parsed =
            match parse_cursor_transcript(child_path, project_dir, parent_model, child_mtime) {
                Ok(p) if !p.turns.is_empty() => p,
                Ok(_) => continue,
                Err(err) => {
                    warnings.push(format!(
                        "failed to parse Cursor subagent `{child_id}`: {err}"
                    ));
                    continue;
                }
            };

        for w in &parsed.warnings {
            warnings.push(format!("subagent `{child_id}`: {w}"));
        }

        let first_prompt = parsed
            .turns
            .first()
            .map(|t| t.user_text.clone())
            .unwrap_or_default();
        let final_assistant_text = parsed
            .turns
            .iter()
            .rev()
            .flat_map(|t| t.items.iter().rev())
            .find_map(|item| match item {
                CanonicalItem::AssistantMessage { text, .. } if !text.trim().is_empty() => {
                    Some(text.clone())
                }
                _ => None,
            });
        let (child_title, _) = resolve_session_title(None, &parsed.turns, child_id);
        let created_at = parsed.first_timestamp.unwrap_or(child_mtime);
        let updated_at = parsed.last_timestamp.unwrap_or(child_mtime).max(created_at);

        let child_session = CanonicalSession {
            source: SourceKind::Cursor,
            native_session_id: native_child_id,
            transcript_path: child_path.clone(),
            project_root: project_root.clone(),
            project_title: project_title.clone(),
            worktree_path: worktree_path.clone(),
            git_branch: None,
            title: child_title,
            has_explicit_title: false,
            entrypoint: EntrypointKind::Cli,
            is_external_mirror: false,
            runtime_mode: RuntimeMode::ApprovalRequired,
            interaction_mode: parsed.interaction_mode,
            model_selection: parent_model.clone(),
            created_at,
            updated_at,
            archived_at: None,
            pull_requests: parsed.pull_requests,
            latest_context_usage: None,
            total_cost_usd: None,
            forked_from_session_id: None,
            turns: parsed.turns,
            sidecar_artifacts: Vec::new(),
            project_settings: None,
            warnings: Vec::new(),
        };

        loaded_children.push(LoadedChild {
            child_id: child_id.clone(),
            normalized_prompt: normalize_prompt_key(&first_prompt),
            final_assistant_text,
            session: child_session,
        });
    }

    // Sort deterministically by (created_at, child_id).
    loaded_children.sort_by(|a, b| {
        a.session
            .created_at
            .cmp(&b.session.created_at)
            .then_with(|| a.child_id.cmp(&b.child_id))
    });

    let mut used_children: HashSet<usize> = HashSet::new();
    let mut matched_refs: HashSet<usize> = HashSet::new();

    // Pass 1: exact normalized prompt match against parent `Subagent`/`Task` tool calls.
    for (r_idx, sref) in subagent_refs.iter().enumerate() {
        let ref_key = normalize_prompt_key(&sref.prompt);
        if ref_key.is_empty() {
            continue;
        }
        if let Some((c_idx, _)) = loaded_children
            .iter()
            .enumerate()
            .find(|(ci, lc)| !used_children.contains(ci) && lc.normalized_prompt == ref_key)
        {
            used_children.insert(c_idx);
            matched_refs.insert(r_idx);
            bind_child_to_subagent_item(
                turns,
                sref,
                &loaded_children[c_idx].child_id,
                loaded_children[c_idx].final_assistant_text.clone(),
                loaded_children[c_idx].session.clone(),
            );
        }
    }

    // Pass 2: prefix match for truncated prompts.
    for (r_idx, sref) in subagent_refs.iter().enumerate() {
        if matched_refs.contains(&r_idx) {
            continue;
        }
        let ref_key = normalize_prompt_key(&sref.prompt);
        if ref_key.len() < 24 {
            continue;
        }
        let prefix: String = ref_key.chars().take(64).collect();
        if let Some((c_idx, _)) = loaded_children.iter().enumerate().find(|(ci, lc)| {
            !used_children.contains(ci)
                && (lc.normalized_prompt.starts_with(&prefix)
                    || ref_key
                        .starts_with(&lc.normalized_prompt.chars().take(64).collect::<String>()))
        }) {
            used_children.insert(c_idx);
            matched_refs.insert(r_idx);
            bind_child_to_subagent_item(
                turns,
                sref,
                &loaded_children[c_idx].child_id,
                loaded_children[c_idx].final_assistant_text.clone(),
                loaded_children[c_idx].session.clone(),
            );
        }
    }

    // Pass 3: attach any remaining unmatched subagent files to the matching/last turn.
    for (c_idx, lc) in loaded_children.into_iter().enumerate() {
        if used_children.contains(&c_idx) {
            continue;
        }
        let target_turn_idx = turns
            .iter()
            .rposition(|t| t.started_at <= lc.session.created_at)
            .unwrap_or(turns.len() - 1);
        let prompt = lc
            .session
            .turns
            .first()
            .map(|t| t.user_text.clone())
            .unwrap_or_default();
        let started_at = lc.session.created_at;
        let completed_at = lc.session.updated_at;
        let title = lc.session.title.clone();
        let model = Some(lc.session.model_selection.model.clone());
        turns[target_turn_idx]
            .items
            .push(CanonicalItem::Subagent(CanonicalSubagent {
                native_agent_id: lc.child_id,
                tool_use_id: None,
                title,
                agent_type: None,
                model,
                prompt,
                result: lc.final_assistant_text,
                attachments: Vec::new(),
                status: ItemStatus::Completed,
                started_at,
                completed_at,
                child_session: Some(Box::new(lc.session)),
            }));
    }
}

fn bind_child_to_subagent_item(
    turns: &mut [crate::model::CanonicalTurn],
    sref: &jsonl::CursorSubagentCallRef,
    child_id: &str,
    final_assistant_text: Option<String>,
    mut child_session: CanonicalSession,
) {
    if let Some(ref desc) = sref.description
        && !desc.trim().is_empty()
    {
        child_session.title = truncate_title(desc);
        child_session.has_explicit_title = true;
    }
    if let Some(ref m) = sref.model
        && is_real_cursor_model(m)
    {
        child_session.model_selection = normalize_cursor_model_selection(Some(m), None);
    }

    if let Some(CanonicalItem::Subagent(sa)) = turns
        .get_mut(sref.turn_index)
        .and_then(|t| t.items.get_mut(sref.item_index))
    {
        sa.native_agent_id = child_id.to_string();
        if sa.result.is_none() {
            sa.result = final_assistant_text;
        }
        sa.started_at = child_session.created_at;
        sa.completed_at = child_session.updated_at;
        if sa.model.is_none() {
            sa.model = Some(child_session.model_selection.model.clone());
        }
        sa.child_session = Some(Box::new(child_session));
    }
}

fn normalize_prompt_key(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn build_cursor_catalog(cfg: &CursorSourceConfig) -> Result<CursorCatalog> {
    let mut entries: HashMap<String, CursorSessionEntry> = HashMap::new();

    if !is_regular_non_symlink_dir(&cfg.raw_cursor_home)
        || !is_regular_non_symlink_dir(&cfg.projects_dir)
        || !check_owner_uid(&cfg.projects_dir, &cfg.cursor_home)
    {
        return Ok(CursorCatalog { entries });
    }

    let tracking_meta = load_ai_tracking_meta(&cfg.cursor_home);
    let cli_state_slug_map = load_agent_cli_state_paths(&cfg.cursor_home);

    let Ok(proj_dirs) = fs::read_dir(&cfg.projects_dir) else {
        return Ok(CursorCatalog { entries });
    };

    for proj_entry in proj_dirs.flatten() {
        let proj_path = proj_entry.path();
        if !is_regular_non_symlink_dir(&proj_path)
            || !check_owner_uid(&proj_path, &cfg.projects_dir)
        {
            continue;
        }
        let proj_slug = proj_entry.file_name().to_string_lossy().to_string();
        if proj_slug.starts_with('.') {
            continue;
        }

        let transcripts_dir = proj_path.join("agent-transcripts");
        if !is_regular_non_symlink_dir(&transcripts_dir)
            || !has_no_symlink_chain(&proj_path, &transcripts_dir)
            || !check_owner_uid(&transcripts_dir, &proj_path)
        {
            continue;
        }

        let sdk_agents = load_sdk_agent_store_meta(&proj_path);
        let slug_cwd = cli_state_slug_map
            .get(&proj_slug)
            .cloned()
            .or_else(|| resolve_cursor_project_slug(&proj_slug));
        let slug_is_t3_ephemeral = proj_slug.contains("t3-cursor-text-");

        let Ok(t_entries) = fs::read_dir(&transcripts_dir) else {
            continue;
        };

        for t_entry in t_entries.flatten() {
            let entry_path = t_entry.path();
            let entry_name = t_entry.file_name().to_string_lossy().to_string();

            // Support both `<sid>/<sid>.jsonl` (standard) and bare `<sid>.jsonl`.
            let (sid_str, session_dir, transcript_path, subagent_paths) =
                if is_regular_non_symlink_dir(&entry_path)
                    && has_no_symlink_chain(&transcripts_dir, &entry_path)
                    && check_owner_uid(&entry_path, &transcripts_dir)
                {
                    let candidate = entry_path.join(format!("{entry_name}.jsonl"));
                    if !is_regular_non_symlink_file(&candidate)
                        || !has_no_symlink_chain(&entry_path, &candidate)
                        || !check_owner_uid(&candidate, &entry_path)
                    {
                        continue;
                    }
                    let subs = discover_subagent_files(&entry_path);
                    (entry_name, Some(entry_path), candidate, subs)
                } else if is_regular_non_symlink_file(&entry_path)
                    && has_no_symlink_chain(&transcripts_dir, &entry_path)
                    && check_owner_uid(&entry_path, &transcripts_dir)
                    && entry_path.extension().and_then(|e| e.to_str()) == Some("jsonl")
                {
                    let Some(stem) = entry_path.file_stem().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    (stem.to_string(), None, entry_path, Vec::new())
                } else {
                    continue;
                };

            let Ok(native_session_id) = NativeSessionId::new(sid_str.clone()) else {
                continue;
            };

            let file_bytes = fs::symlink_metadata(&transcript_path)
                .map(|m| m.len())
                .unwrap_or(0);
            if file_bytes == 0 {
                continue;
            }

            let probe = probe_cursor_transcript_fast(&transcript_path);
            let sdk_meta = sdk_agents.get(&sid_str);
            let track_meta = tracking_meta.get(&sid_str);

            let resolved_cwd = sdk_meta
                .and_then(|m| m.workspace_ref.clone())
                .or_else(|| slug_cwd.clone())
                .or_else(|| infer_cwd_from_observed_paths(&probe.observed_paths, Some(&proj_slug)));

            let explicit_title = track_meta
                .and_then(|t| t.title.clone())
                .filter(|s| !s.trim().is_empty());
            let (title, has_explicit_title) = match explicit_title {
                Some(t) => (Some(truncate_title(&t)), true),
                None => (probe.first_user_title.map(|t| truncate_title(&t)), false),
            };

            let model = sdk_meta
                .and_then(|m| m.model.clone())
                .or_else(|| track_meta.and_then(|t| t.model.clone()));
            let model_options = sdk_meta
                .map(|m| m.model_options.clone())
                .unwrap_or_default();
            let usage = sdk_meta.and_then(|m| m.usage.clone());
            let tracking_mode = track_meta.and_then(|t| t.mode.clone());

            let sdk_t3 = sdk_meta
                .and_then(|m| m.name.as_deref())
                .is_some_and(|n| n.starts_with("T3 Code "));
            let is_t3_originated = slug_is_t3_ephemeral || sdk_t3 || probe.is_t3_originated;

            let mtime = deterministic_file_mtime(&transcript_path);
            let created_at_hint = sdk_meta
                .and_then(|m| m.created_at)
                .or(probe.first_timestamp);
            let updated_at_hint = sdk_meta
                .and_then(|m| m.updated_at)
                .or_else(|| track_meta.and_then(|t| t.updated_at))
                .or(probe.last_timestamp);
            let modified_at = updated_at_hint.or(Some(mtime));

            entries.entry(sid_str).or_insert(CursorSessionEntry {
                session_id: native_session_id,
                project_slug: proj_slug.clone(),
                project_dir: proj_path.clone(),
                session_dir,
                transcript_path,
                subagent_paths,
                resolved_cwd,
                title,
                has_explicit_title,
                model,
                model_options,
                usage,
                tracking_mode,
                created_at_hint,
                updated_at_hint,
                has_importable_turns: probe.has_importable_turns,
                is_t3_originated,
                file_bytes,
                tool_call_count: probe.tool_call_count,
                modified_at,
            });
        }
    }

    Ok(CursorCatalog { entries })
}

fn discover_subagent_files(session_dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let sub_dir = session_dir.join("subagents");
    if !is_regular_non_symlink_dir(&sub_dir)
        || !has_no_symlink_chain(session_dir, &sub_dir)
        || !check_owner_uid(&sub_dir, session_dir)
    {
        return out;
    }
    let Ok(rd) = fs::read_dir(&sub_dir) else {
        return out;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if !is_regular_non_symlink_file(&p)
            || !has_no_symlink_chain(&sub_dir, &p)
            || !check_owner_uid(&p, &sub_dir)
        {
            continue;
        }
        if p.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if NativeSessionId::new(stem).is_err() {
            continue;
        }
        if fs::symlink_metadata(&p).is_ok_and(|m| m.len() > 0) {
            out.push((stem.to_string(), p));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

struct FastCursorProbe {
    has_importable_turns: bool,
    is_t3_originated: bool,
    first_user_title: Option<String>,
    first_timestamp: Option<DateTime<Utc>>,
    last_timestamp: Option<DateTime<Utc>>,
    tool_call_count: usize,
    observed_paths: Vec<PathBuf>,
}

fn probe_cursor_transcript_fast(path: &Path) -> FastCursorProbe {
    let mut out = FastCursorProbe {
        has_importable_turns: false,
        is_t3_originated: false,
        first_user_title: None,
        first_timestamp: None,
        last_timestamp: None,
        tool_call_count: 0,
        observed_paths: Vec::new(),
    };
    let Ok(file) = File::open(path) else {
        return out;
    };
    let mut reader = BufReader::new(file);
    let mut raw_buf = Vec::with_capacity(2048);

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
        let Ok(obj) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(role) = obj.get("role").and_then(Value::as_str) else {
            continue;
        };
        let Some(content) = obj
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_array)
        else {
            continue;
        };

        if role == "user" {
            for blk in content {
                if blk.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(t) = blk.get("text").and_then(Value::as_str)
                {
                    if has_t3_origin_marker(t) {
                        out.is_t3_originated = true;
                    }
                    if let Some(ts) = extract_timestamp_tag(t) {
                        if out.first_timestamp.is_none() {
                            out.first_timestamp = Some(ts);
                        }
                        out.last_timestamp = Some(out.last_timestamp.map_or(ts, |p| p.max(ts)));
                    }
                    let extracted = extract_clean_user_query(t);
                    if !extracted.is_system_bootstrap && !extracted.text.trim().is_empty() {
                        out.has_importable_turns = true;
                        if out.first_user_title.is_none() {
                            let first_line = extracted
                                .text
                                .lines()
                                .map(str::trim)
                                .find(|l| !l.is_empty())
                                .unwrap_or(&extracted.text);
                            out.first_user_title = Some(first_line.to_string());
                        }
                    } else if t.contains("<image_files>") {
                        out.has_importable_turns = true;
                    }
                }
            }
        } else if role == "assistant" {
            for blk in content {
                match blk.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if blk
                            .get("text")
                            .and_then(Value::as_str)
                            .is_some_and(|t| !t.trim().is_empty())
                        {
                            out.has_importable_turns = true;
                        }
                    }
                    Some("tool_use") => {
                        out.has_importable_turns = true;
                        out.tool_call_count += 1;
                        if out.observed_paths.len() < 16
                            && let Some(inp) = blk.get("input").and_then(Value::as_object)
                        {
                            for key in ["working_directory", "target_directory", "path"] {
                                if let Some(s) = inp.get(key).and_then(Value::as_str)
                                    && s.starts_with('/')
                                    && !s.contains("/.cursor/")
                                    && !s.contains("t3-cursor-text-")
                                {
                                    out.observed_paths.push(PathBuf::from(s));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    out
}

fn load_ai_tracking_meta(cursor_home: &Path) -> HashMap<String, TrackingMeta> {
    let mut out: HashMap<String, TrackingMeta> = HashMap::new();
    let tracking_dir = cursor_home.join("ai-tracking");
    let db_path = tracking_dir.join("ai-code-tracking.db");
    if !is_regular_non_symlink_dir(&tracking_dir)
        || !is_regular_non_symlink_file(&db_path)
        || !has_no_symlink_chain(cursor_home, &db_path)
        || !check_owner_uid(&db_path, cursor_home)
    {
        return out;
    }

    let Ok(conn) = Connection::open_with_flags(
        &db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    ) else {
        return out;
    };

    // 1. Read conversation_summaries when populated.
    if let Ok(mut stmt) = conn.prepare(
        "SELECT conversationId, title, model, mode, updatedAt
         FROM conversation_summaries
         WHERE conversationId IS NOT NULL",
    ) && let Ok(rows) = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, Option<String>>(1)?,
            r.get::<_, Option<String>>(2)?,
            r.get::<_, Option<String>>(3)?,
            r.get::<_, Option<i64>>(4)?,
        ))
    }) {
        for row in rows.flatten() {
            let (cid, title, model, mode, updated_ms) = row;
            let entry = out.entry(cid).or_default();
            if entry.title.is_none() {
                entry.title = title.filter(|s| !s.trim().is_empty());
            }
            if entry.model.is_none() {
                entry.model = model.filter(|s| is_real_cursor_model(s));
            }
            if entry.mode.is_none() {
                entry.mode = mode.filter(|s| !s.trim().is_empty());
            }
            if entry.updated_at.is_none() {
                entry.updated_at = updated_ms.and_then(millis_to_utc);
            }
        }
    }

    // 2. Supplement model from ai_code_hashes (latest non-empty model per conversationId).
    if let Ok(mut stmt) = conn.prepare(
        "SELECT conversationId, model
         FROM ai_code_hashes
         WHERE conversationId IS NOT NULL AND model IS NOT NULL AND model != ''
         ORDER BY COALESCE(timestamp, createdAt) DESC",
    ) && let Ok(rows) =
        stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
    {
        for (cid, model) in rows.flatten() {
            if is_real_cursor_model(&model) {
                let entry = out.entry(cid).or_default();
                if entry.model.is_none() {
                    entry.model = Some(model);
                }
            }
        }
    }

    out
}

fn load_agent_cli_state_paths(cursor_home: &Path) -> HashMap<String, PathBuf> {
    let mut out = HashMap::new();
    let state_path = cursor_home.join("agent-cli-state.json");
    if !is_regular_non_symlink_file(&state_path) || !check_owner_uid(&state_path, cursor_home) {
        return out;
    }
    let Ok(bytes) = read_bounded_bytes(&state_path, MAX_STATE_JSON_BYTES) else {
        return out;
    };
    let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
        return out;
    };
    let Some(map) = val.get("workerIdsByDisplayName").and_then(Value::as_object) else {
        return out;
    };
    let home = dirs::home_dir();
    for key in map.keys() {
        let raw_path = key.split(" @ ").next().unwrap_or(key).trim();
        let resolved = if let Some(rest) = raw_path.strip_prefix("~/") {
            home.as_ref().map(|h| h.join(rest))
        } else if raw_path.starts_with('/') {
            Some(PathBuf::from(raw_path))
        } else {
            None
        };
        if let Some(pb) = resolved {
            let slug = cursor_slug_for_path(&pb);
            if !slug.is_empty() {
                out.entry(slug).or_insert(pb);
            }
        }
    }
    out
}

fn load_sdk_agent_store_meta(proj_dir: &Path) -> HashMap<String, SdkAgentMeta> {
    let mut out: HashMap<String, SdkAgentMeta> = HashMap::new();
    let store_dir = proj_dir.join("sdk-agent-store");
    if !is_regular_non_symlink_dir(&store_dir)
        || !has_no_symlink_chain(proj_dir, &store_dir)
        || !check_owner_uid(&store_dir, proj_dir)
    {
        return out;
    }
    let Ok(rd) = fs::read_dir(&store_dir) else {
        return out;
    };
    for sub in rd.flatten() {
        let sub_path = sub.path();
        if !is_regular_non_symlink_dir(&sub_path)
            || !has_no_symlink_chain(&store_dir, &sub_path)
            || !check_owner_uid(&sub_path, &store_dir)
        {
            continue;
        }
        let db_path = sub_path.join("index.db");
        if !is_regular_non_symlink_file(&db_path)
            || !has_no_symlink_chain(&sub_path, &db_path)
            || !check_owner_uid(&db_path, &sub_path)
        {
            continue;
        }
        let Ok(conn) = Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        ) else {
            continue;
        };

        if let Ok(mut stmt) =
            conn.prepare("SELECT agent_id, workspace_ref, name, created_at, updated_at FROM agents")
            && let Ok(rows) = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, Option<String>>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, Option<String>>(4)?,
                ))
            })
        {
            for row in rows.flatten() {
                let (aid, ws, name, created, updated) = row;
                let entry = out.entry(aid).or_default();
                if let Some(w) = ws.filter(|s| s.starts_with('/')) {
                    entry.workspace_ref = Some(PathBuf::from(w));
                }
                entry.name = name.filter(|s| !s.trim().is_empty());
                entry.created_at = created.as_deref().and_then(parse_rfc3339_utc);
                entry.updated_at = updated.as_deref().and_then(parse_rfc3339_utc);
            }
        }

        if let Ok(mut stmt) = conn.prepare(
            "SELECT agent_id, model, model_params_json, usage_json
             FROM runs
             ORDER BY turn_number DESC",
        ) && let Ok(rows) = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, Option<String>>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, Option<String>>(3)?,
            ))
        }) {
            for row in rows.flatten() {
                let (aid, model, params_json, usage_json) = row;
                let entry = out.entry(aid).or_default();
                if entry.model.is_none() {
                    entry.model = model.filter(|s| is_real_cursor_model(s));
                }
                if entry.model_options.is_empty()
                    && let Some(pj) = params_json
                    && let Ok(arr) = serde_json::from_str::<Vec<ModelOption>>(&pj)
                {
                    entry.model_options = arr;
                }
                if entry.usage.is_none()
                    && let Some(uj) = usage_json
                {
                    entry.usage = parse_sdk_usage_json(&uj, entry.model.as_deref());
                }
            }
        }
    }
    out
}

fn parse_sdk_usage_json(raw: &str, model: Option<&str>) -> Option<TokenUsage> {
    let v: Value = serde_json::from_str(raw).ok()?;
    let input = v.get("inputTokens").and_then(Value::as_u64).unwrap_or(0);
    let output = v.get("outputTokens").and_then(Value::as_u64).unwrap_or(0);
    let cache_read = v
        .get("cacheReadTokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_write = v
        .get("cacheWriteTokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning = v
        .get("reasoningTokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if input == 0 && output == 0 && cache_read == 0 {
        return None;
    }
    let uncached = input.saturating_sub(cache_read).saturating_sub(cache_write);
    Some(TokenUsage {
        input_tokens: uncached,
        output_tokens: output,
        cached_input_tokens: cache_read,
        cache_creation_tokens: cache_write,
        reasoning_tokens: reasoning,
        max_context_tokens: 200_000,
        models: model.map(|m| vec![m.to_string()]).unwrap_or_default(),
    })
}

/// Normalizes a single path component the way Cursor encodes `~/.cursor/projects/<slug>`:
/// replaces any contiguous run of non-alphanumeric characters with `-` and trims leading/trailing `-`.
pub(crate) fn cursor_slug_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    let mut prev_dash = false;
    for ch in segment.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_end_matches('-').to_string()
}

pub(crate) fn cursor_slug_for_path(path: &Path) -> String {
    let parts: Vec<String> = path
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(os) => {
                let s = cursor_slug_segment(&os.to_string_lossy());
                (!s.is_empty()).then_some(s)
            }
            _ => None,
        })
        .collect();
    parts.join("-")
}

/// Resolves a Cursor project slug (e.g. `Users-mcuelenaere-Projects-personal-the-ink-press`,
/// `Users-mcuelenaere-t3-worktrees-esphome-fp2-ng-t3-86bc182a-0ce0251654de5764`, or
/// `Users-mcuelenaere-Projects-totem-totem-code-workspace`) back to its real filesystem directory
/// by walking existing directory entries and matching normalized slug prefixes longest-first.
pub fn resolve_cursor_project_slug(slug: &str) -> Option<PathBuf> {
    if slug.is_empty() || slug == "empty-window" || slug.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }

    let mut visits = 0usize;
    let mut found = None;

    // Fast-path well-known roots (HOME, temp_dir, /tmp) so traverse-only or sandboxed parent
    // directories never block resolution beneath the user's home or temp directory.
    let mut anchor_roots: Vec<PathBuf> = Vec::new();
    if let Some(home) = dirs::home_dir() {
        if let Ok(c) = canonicalize_clean(&home) {
            anchor_roots.push(c);
        }
        anchor_roots.push(home);
    }
    let tmp = std::env::temp_dir();
    if let Ok(c) = canonicalize_clean(&tmp) {
        anchor_roots.push(c);
    }
    anchor_roots.push(tmp);
    anchor_roots.push(PathBuf::from("/private/tmp"));
    anchor_roots.push(PathBuf::from("/tmp"));

    for anchor in anchor_roots {
        let anchor_slug = cursor_slug_for_path(&anchor);
        if anchor_slug.is_empty() {
            continue;
        }
        if slug == anchor_slug {
            if anchor.exists() {
                found = Some(anchor);
                break;
            }
        } else if let Some(rest) = slug.strip_prefix(&anchor_slug)
            && let Some(after_dash) = rest.strip_prefix('-')
            && let Some(p) = walk_slug(&anchor, after_dash, &mut visits)
        {
            found = Some(p);
            break;
        }
    }

    if found.is_none() {
        let root = PathBuf::from("/");
        found = walk_slug(&root, slug, &mut visits);
    }

    let found = found?;
    // If Cursor indexed a `.code-workspace` file, use its containing directory as workspace root.
    if fs::metadata(&found).is_ok_and(|m| m.is_file()) {
        return found.parent().map(Path::to_path_buf);
    }
    Some(found)
}

fn walk_slug(cur_dir: &Path, remaining: &str, visits: &mut usize) -> Option<PathBuf> {
    if remaining.is_empty() {
        return Some(cur_dir.to_path_buf());
    }
    if *visits >= MAX_SLUG_WALK_VISITS {
        return None;
    }
    *visits += 1;

    let mut matches: Vec<(usize, bool, PathBuf, String)> = Vec::new();
    if let Ok(rd) = fs::read_dir(cur_dir) {
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let seg = cursor_slug_segment(&name);
            if seg.is_empty() {
                continue;
            }
            if remaining == seg {
                let p = entry.path();
                let is_dir = entry.file_type().is_ok_and(|t| t.is_dir());
                matches.push((seg.len(), is_dir, p, String::new()));
            } else if let Some(rest) = remaining.strip_prefix(&seg)
                && let Some(after_dash) = rest.strip_prefix('-')
            {
                let p = entry.path();
                if entry
                    .file_type()
                    .is_ok_and(|t| t.is_dir() || t.is_symlink())
                {
                    matches.push((seg.len(), true, p, after_dash.to_string()));
                }
            }
        }
    } else {
        // Fallback for traverse-only (`chmod 711`) directories where `read_dir` is denied:
        // directly probe dash-delimited prefixes via `fs::metadata`.
        let dash_positions: Vec<usize> = remaining
            .match_indices('-')
            .map(|(i, _)| i)
            .chain(std::iter::once(remaining.len()))
            .collect();
        for &end in dash_positions.iter().rev() {
            let prefix = &remaining[..end];
            let next_rem = if end < remaining.len() {
                remaining[end + 1..].to_string()
            } else {
                String::new()
            };
            for candidate_name in [prefix.to_string(), format!(".{prefix}")] {
                let p = cur_dir.join(&candidate_name);
                if let Ok(meta) = fs::metadata(&p)
                    && (next_rem.is_empty() || meta.is_dir())
                {
                    matches.push((prefix.len(), meta.is_dir(), p, next_rem.clone()));
                }
            }
        }
    }

    // Try longest matching segment first (handles hyphenated names like `the-ink-press` cleanly),
    // preferring directories over files on ties.
    matches.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    for (_, _, next_path, next_rem) in matches {
        if next_rem.is_empty() {
            return Some(next_path);
        }
        if let Some(found) = walk_slug(&next_path, &next_rem, visits) {
            return Some(found);
        }
    }
    None
}

fn infer_cwd_from_observed_paths(
    observed: &[PathBuf],
    project_slug: Option<&str>,
) -> Option<PathBuf> {
    if observed.is_empty() {
        return None;
    }
    // 1. If we have a project slug, find an ancestor of any observed path whose slug matches!
    if let Some(slug) = project_slug {
        let stripped_ws_slug = slug.strip_suffix("-code-workspace");
        for p in observed {
            for anc in p.ancestors() {
                if anc.as_os_str().is_empty() || anc == Path::new("/") {
                    continue;
                }
                let anc_slug = cursor_slug_for_path(anc);
                if anc_slug == slug {
                    return Some(anc.to_path_buf());
                }
                // For `<dir>/<name>.code-workspace`, `<dir>` has slug prefix of `slug`.
                if let Some(ws_prefix) = stripped_ws_slug
                    && ws_prefix.starts_with(&anc_slug)
                    && anc_slug.len() + 1 < ws_prefix.len()
                    && ws_prefix.as_bytes().get(anc_slug.len()) == Some(&b'-')
                {
                    let remainder = &ws_prefix[anc_slug.len() + 1..];
                    if !remainder.contains('-')
                        || anc.join(format!("{remainder}.code-workspace")).exists()
                    {
                        return Some(anc.to_path_buf());
                    }
                }
            }
        }
    }

    // 2. Fallback: find deepest common directory ancestor across observed paths (preferring git root).
    let dirs: Vec<PathBuf> = observed
        .iter()
        .map(|p| {
            if p.is_file() || p.extension().is_some() {
                p.parent().unwrap_or(p).to_path_buf()
            } else {
                p.clone()
            }
        })
        .collect();
    let first = dirs.first()?;
    let mut common = first.clone();
    for d in dirs.iter().skip(1) {
        while !d.starts_with(&common) {
            if let Some(parent) = common.parent() {
                common = parent.to_path_buf();
            } else {
                break;
            }
        }
    }
    if common != Path::new("/") && common.components().count() >= 3 {
        Some(common)
    } else {
        first
            .ancestors()
            .find(|a| a.join(".git").exists())
            .map(Path::to_path_buf)
            .or_else(|| (first.components().count() >= 3).then(|| first.clone()))
    }
}

fn fallback_cwd_from_slug(cursor_home: &Path, slug: &str) -> PathBuf {
    if slug.is_empty() || slug == "empty-window" || slug.chars().all(|c| c.is_ascii_digit()) {
        return cursor_home.join("unknown-workspace");
    }
    let clean = slug.strip_suffix("-code-workspace").unwrap_or(slug);
    let known_root = clean.starts_with("Users-")
        || clean.starts_with("home-")
        || clean.starts_with("var-")
        || clean.starts_with("tmp-")
        || clean.starts_with("private-")
        || clean.starts_with("opt-")
        || clean.starts_with("srv-")
        || clean.starts_with("mnt-");
    if known_root {
        PathBuf::from(format!("/{}", clean.replace('-', "/")))
    } else {
        cursor_home.join("unknown-workspace")
    }
}

fn resolve_project_and_git(cwd: &Path) -> (PathBuf, Option<PathBuf>) {
    let canon_cwd = canonicalize_clean(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    crate::claude::jsonl::resolve_project_and_worktree(&canon_cwd)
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
            let first_line = trimmed
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or(trimmed);
            if !first_line.is_empty() {
                return (truncate_title(first_line), false);
            }
        }
    }
    (format!("Cursor session {fallback_id}"), false)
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

fn millis_to_utc(ms: i64) -> Option<DateTime<Utc>> {
    Utc.timestamp_millis_opt(ms).single()
}

fn parse_rfc3339_utc(raw: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

pub use crate::cursor::jsonl::{
    looks_like_cursor_transcript as looks_like_cursor_file,
    probe_cursor_file_session_key as probe_cursor_session_key,
};

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn encodes_and_resolves_cursor_project_slugs_with_hyphens_dots_and_underscores() {
        let tmp = TempDir::new().unwrap();
        let root = canonicalize_clean(tmp.path()).unwrap();
        let dot_dir = root
            .join(".t3")
            .join("worktrees")
            .join("esphome_fp2_ng")
            .join("the-ink-press");
        fs::create_dir_all(&dot_dir).unwrap();

        let slug = cursor_slug_for_path(&dot_dir);
        assert!(slug.ends_with("-t3-worktrees-esphome-fp2-ng-the-ink-press"));

        let resolved = resolve_cursor_project_slug(&slug).unwrap();
        assert_eq!(canonicalize_clean(&resolved).unwrap(), dot_dir);

        // `.code-workspace` file resolves to its parent directory.
        let ws_file = dot_dir.join("totem.code-workspace");
        fs::write(&ws_file, "{}").unwrap();
        let ws_slug = cursor_slug_for_path(&ws_file);
        assert!(ws_slug.ends_with("-totem-code-workspace"));
        let resolved_ws = resolve_cursor_project_slug(&ws_slug).unwrap();
        assert_eq!(canonicalize_clean(&resolved_ws).unwrap(), dot_dir);
    }
}
