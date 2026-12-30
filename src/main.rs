use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Result, bail};
use clap::Parser;
use serde::Serialize;

use t3_importer::antigravity::{
    AntigravitySourceConfig, looks_like_antigravity_transcript, probe_antigravity_file_session_key,
};
use t3_importer::claude::ClaudeSourceConfig;
use t3_importer::claude::jsonl::NoImportableTurnsError;
use t3_importer::claude::path_guard::{canonicalize_clean, is_regular_non_symlink_file};
use t3_importer::cli::{Cli, Commands, ScanArgs, SelectionArgs, SourceArg};
use t3_importer::codex::{CodexSourceConfig, looks_like_codex_rollout, probe_rollout_session_key};
use t3_importer::cursor::{CursorSourceConfig, looks_like_cursor_file, probe_cursor_session_key};
use t3_importer::grok::{GrokSourceConfig, looks_like_grok_file, probe_grok_session_key};
use t3_importer::model::{
    CanonicalSession, DiscoveredSession, NativeSessionId, SourceKind, ThreadState,
};
use t3_importer::opencode::{
    OpenCodeSourceConfig, looks_like_opencode_file, probe_opencode_file_session_key,
};
use t3_importer::plan::{PlanOptions, SessionPlan, plan_session};
use t3_importer::t3::read::ExistingT3State;
use t3_importer::t3::verify::verify_imported_state;
use t3_importer::t3::write::{ApplyMetrics, ApplyResult, apply_session_with_policy};
use t3_importer::t3::{
    ApplyMode, ApplySessionGuard, T3Paths, backup_database, check_schema_compatible,
    check_schema_with_policy, detect_apply_mode, open_readonly, open_readwrite_for_mode,
};

#[cfg(unix)]
fn reset_sigpipe_default() {
    // Allow piping `t3-importer scan --source all | head` without a Rust BrokenPipe panic.
    unsafe extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
    }
    const SIGPIPE: i32 = 13;
    const SIG_DFL: usize = 0;
    // SAFETY: Setting `SIGPIPE` to `SIG_DFL` at process start before spawning threads is standard POSIX.
    unsafe {
        let _ = signal(SIGPIPE, SIG_DFL);
    }
}

/// Strips terminal control characters (ANSI CSI/OSC escapes, BEL, CR, etc.) when printing
/// untrusted session titles, IDs, or workspace paths to human terminal stdout/stderr.
fn sanitize_terminal(raw: &str) -> String {
    raw.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

struct SourceConfigs {
    claude: ClaudeSourceConfig,
    codex: CodexSourceConfig,
    opencode: OpenCodeSourceConfig,
    antigravity: AntigravitySourceConfig,
    grok: GrokSourceConfig,
    cursor: CursorSourceConfig,
}

fn main() -> Result<()> {
    #[cfg(unix)]
    reset_sigpipe_default();
    let cli = Cli::parse();
    let t3_paths = match cli.t3_home {
        Some(dir) => T3Paths::from_base_dir(dir),
        None => T3Paths::default_paths()?,
    };
    let sources = SourceConfigs {
        claude: match cli.claude_home {
            Some(dir) => ClaudeSourceConfig::from_claude_home(dir),
            None => ClaudeSourceConfig::default_paths()?,
        },
        codex: match cli.codex_home {
            Some(dir) => CodexSourceConfig::from_codex_home(dir),
            None => CodexSourceConfig::default_paths()?,
        },
        opencode: match cli.opencode_home {
            Some(dir) => OpenCodeSourceConfig::from_data_dir(dir),
            None => OpenCodeSourceConfig::default_paths()?,
        },
        antigravity: match cli.antigravity_home {
            Some(dir) => AntigravitySourceConfig::from_base_dir(dir),
            None => AntigravitySourceConfig::default_paths()?,
        },
        grok: match cli.grok_home {
            Some(dir) => GrokSourceConfig::from_grok_home(dir),
            None => GrokSourceConfig::default_paths()?,
        },
        cursor: match cli.cursor_home {
            Some(dir) => CursorSourceConfig::from_cursor_home(dir),
            None => CursorSourceConfig::default_paths()?,
        },
    };

    match cli.command {
        Commands::Scan(args) => cmd_scan(&t3_paths, &sources, &args, cli.json),
        Commands::Plan(args) => cmd_plan(&t3_paths, &sources, &args, cli.json),
        Commands::Apply(args) => cmd_apply(&t3_paths, &sources, &args, cli.json),
        Commands::Verify => cmd_verify(&t3_paths, cli.json),
    }
}

#[derive(Debug, Serialize)]
struct ScanRow {
    source: SourceKind,
    session_id: String,
    status: String,
    entrypoint: String,
    cwd: String,
    title: String,
    bytes: u64,
    subagents: usize,
    tool_results: usize,
    t3_thread_id: Option<String>,
}

#[derive(Debug, Serialize)]
struct ScanOutput {
    source: String,
    sources: Vec<SourceKind>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    schema_warnings: Vec<String>,
    total_discovered: usize,
    importable: usize,
    updatable: usize,
    continued: usize,
    already_in_t3: usize,
    deleted_in_t3: usize,
    unmatched_t3_entrypoint: usize,
    external_mirror: usize,
    rows: Vec<ScanRow>,
}

fn ensure_sources_implemented(source_arg: SourceArg) -> Result<Vec<SourceKind>> {
    let sources = source_arg.resolved_sources();
    for source in &sources {
        if !source.is_implemented() {
            bail!(
                "source `{}` is modeled in the domain IR but not yet implemented (supported: `--source claude`, `--source codex`, `--source opencode`, `--source antigravity`, `--source grok-build`, `--source cursor`, `--source all`)",
                source
            );
        }
    }
    Ok(sources)
}

fn source_json_label(arg: SourceArg) -> &'static str {
    // Preserve backward-compatible `SourceKind` serde kebab-case string (`"claude-code"`)
    // for single-source `scan --json` output while supporting `"all"`.
    match arg {
        SourceArg::Claude => "claude-code",
        SourceArg::Codex => "codex",
        SourceArg::All => "all",
        SourceArg::Opencode => "open-code",
        SourceArg::Antigravity => "antigravity",
        SourceArg::GrokBuild => "grok-build",
        SourceArg::Cursor => "cursor",
    }
}

fn source_arg_label(arg: SourceArg) -> &'static str {
    match arg {
        SourceArg::Claude => "claude",
        SourceArg::Codex => "codex",
        SourceArg::All => "all",
        SourceArg::Opencode => "opencode",
        SourceArg::Antigravity => "antigravity",
        SourceArg::GrokBuild => "grok-build",
        SourceArg::Cursor => "cursor",
    }
}

fn discover_for_sources(
    sources: &[SourceKind],
    cfgs: &SourceConfigs,
) -> Result<Vec<DiscoveredSession>> {
    let mut all = Vec::new();
    for src in sources {
        match src {
            SourceKind::ClaudeCode => {
                all.extend(t3_importer::claude::discover_sessions(&cfgs.claude)?);
            }
            SourceKind::Codex => {
                all.extend(t3_importer::codex::discover_sessions(&cfgs.codex)?);
            }
            SourceKind::OpenCode => {
                all.extend(t3_importer::opencode::discover_sessions(&cfgs.opencode)?);
            }
            SourceKind::Antigravity => {
                all.extend(t3_importer::antigravity::discover_sessions(
                    &cfgs.antigravity,
                )?);
            }
            SourceKind::GrokBuild => {
                all.extend(t3_importer::grok::discover_sessions(&cfgs.grok)?);
            }
            SourceKind::Cursor => {
                all.extend(t3_importer::cursor::discover_sessions(&cfgs.cursor)?);
            }
        }
    }
    Ok(all)
}

fn cmd_scan(
    t3_paths: &T3Paths,
    cfgs: &SourceConfigs,
    args: &ScanArgs,
    as_json: bool,
) -> Result<()> {
    let sources = ensure_sources_implemented(args.source)?;

    let conn = open_readonly(t3_paths)?;
    let schema = check_schema_compatible(&conn, false)?;
    let existing = ExistingT3State::load_summary(&conn)?;

    let mut discovered = discover_for_sources(&sources, cfgs)?;
    if let Some(proj_filter) = &args.project {
        discovered.retain(|s| s.cwd.as_ref().is_some_and(|c| c.starts_with(proj_filter)));
    }

    let mut out = ScanOutput {
        source: source_json_label(args.source).to_string(),
        sources: sources.clone(),
        schema_warnings: schema.warnings.clone(),
        total_discovered: discovered.len(),
        importable: 0,
        updatable: 0,
        continued: 0,
        already_in_t3: 0,
        deleted_in_t3: 0,
        unmatched_t3_entrypoint: 0,
        external_mirror: 0,
        rows: Vec::new(),
    };

    for s in discovered {
        let state = existing.classify_thread(s.source, &s.native_session_id);
        let (status, t3_tid, show_default) = match state {
            ThreadState::T3Owned { thread_id } => {
                out.already_in_t3 += 1;
                (
                    "already_in_t3".to_string(),
                    Some(thread_id.into_inner()),
                    false,
                )
            }
            ThreadState::Deleted { thread_id } => {
                out.deleted_in_t3 += 1;
                (
                    "deleted_in_t3".to_string(),
                    Some(thread_id.into_inner()),
                    false,
                )
            }
            ThreadState::Continued { thread_id, .. } => {
                out.continued += 1;
                ("continued".to_string(), Some(thread_id.into_inner()), true)
            }
            ThreadState::Imported { thread_id, .. } => {
                out.updatable += 1;
                ("updatable".to_string(), Some(thread_id.into_inner()), true)
            }
            ThreadState::Absent => {
                if s.is_external_mirror {
                    out.external_mirror += 1;
                    ("external_mirror".to_string(), None, false)
                } else if s.entrypoint.is_t3_originated() {
                    out.unmatched_t3_entrypoint += 1;
                    ("unmatched_t3_entrypoint".to_string(), None, false)
                } else {
                    out.importable += 1;
                    ("importable".to_string(), None, true)
                }
            }
        };

        if args.show_all || show_default {
            out.rows.push(ScanRow {
                source: s.source,
                session_id: s.native_session_id.into_inner(),
                status,
                entrypoint: format_entrypoint(&s.entrypoint),
                cwd: s
                    .cwd
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| s.project_slug.clone()),
                title: s.title.unwrap_or_else(|| "(untitled)".to_string()),
                bytes: s.file_bytes,
                subagents: s.subagent_count,
                tool_results: s.tool_result_count,
                t3_thread_id: t3_tid,
            });
        }
    }

    if as_json {
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        for w in &schema.warnings {
            eprintln!("WARN: {w}");
        }
        let mirror_suffix = if out.external_mirror > 0 {
            format!(", {} external mirrors", out.external_mirror)
        } else {
            String::new()
        };
        println!(
            "Scanned {} [{}] sessions: {} importable, {} updatable, {} continued, {} already in T3, {} deleted, {} unmatched t3-originated{}",
            out.total_discovered,
            out.source,
            out.importable,
            out.updatable,
            out.continued,
            out.already_in_t3,
            out.deleted_in_t3,
            out.unmatched_t3_entrypoint,
            mirror_suffix,
        );
        if !out.rows.is_empty() {
            println!();
            println!(
                "{:<11} {:<38} {:<24} {:<14} {:<7} TITLE / CWD",
                "SOURCE", "SESSION ID", "STATUS", "ENTRY", "SUBAGTS"
            );
            for r in &out.rows {
                println!(
                    "{:<11} {:<38} {:<24} {:<14} {:<7} {} ({})",
                    r.source.slug(),
                    sanitize_terminal(&r.session_id),
                    r.status,
                    sanitize_terminal(&r.entrypoint),
                    r.subagents,
                    sanitize_terminal(&r.title),
                    sanitize_terminal(&r.cwd),
                );
            }
        }
    }

    Ok(())
}

fn format_entrypoint(ep: &t3_importer::model::EntrypointKind) -> String {
    match ep {
        t3_importer::model::EntrypointKind::Cli => "cli".to_string(),
        t3_importer::model::EntrypointKind::SdkCli => "sdk-cli".to_string(),
        t3_importer::model::EntrypointKind::T3Code => "t3-code".to_string(),
        t3_importer::model::EntrypointKind::Other(s) => s.clone(),
        t3_importer::model::EntrypointKind::Unknown => "unknown".to_string(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum SessionCandidate {
    ClaudeFile(PathBuf),
    CodexSession {
        session_id: NativeSessionId,
        rollout_hint: Option<PathBuf>,
    },
    CodexFiles(Vec<PathBuf>),
    OpenCodeSession(NativeSessionId),
    OpenCodeFile(PathBuf),
    AntigravitySession(NativeSessionId),
    AntigravityFile(PathBuf),
    GrokSession(NativeSessionId),
    GrokFile(PathBuf),
    CursorSession(NativeSessionId),
    CursorFile(PathBuf),
}

fn candidate_dedup_key(cand: &SessionCandidate) -> Option<(SourceKind, String)> {
    match cand {
        SessionCandidate::CodexSession { session_id, .. } => {
            Some((SourceKind::Codex, session_id.as_str().to_string()))
        }
        SessionCandidate::CodexFiles(paths) => paths
            .first()
            .and_then(|p| probe_rollout_session_key(p))
            .map(|sid| (SourceKind::Codex, sid)),
        SessionCandidate::OpenCodeSession(session_id) => {
            Some((SourceKind::OpenCode, session_id.as_str().to_string()))
        }
        SessionCandidate::OpenCodeFile(p) => {
            probe_opencode_file_session_key(p).map(|sid| (SourceKind::OpenCode, sid))
        }
        SessionCandidate::AntigravitySession(session_id) => {
            Some((SourceKind::Antigravity, session_id.as_str().to_string()))
        }
        SessionCandidate::AntigravityFile(p) => {
            probe_antigravity_file_session_key(p).map(|sid| (SourceKind::Antigravity, sid))
        }
        SessionCandidate::GrokSession(session_id) => {
            Some((SourceKind::GrokBuild, session_id.as_str().to_string()))
        }
        SessionCandidate::GrokFile(p) => {
            probe_grok_session_key(p).map(|sid| (SourceKind::GrokBuild, sid))
        }
        SessionCandidate::CursorSession(session_id) => {
            Some((SourceKind::Cursor, session_id.as_str().to_string()))
        }
        SessionCandidate::CursorFile(p) => {
            probe_cursor_session_key(p).map(|sid| (SourceKind::Cursor, sid))
        }
        SessionCandidate::ClaudeFile(p) => {
            if is_regular_non_symlink_file(p) {
                canonicalize_clean(p)
                    .ok()
                    .map(|cp| (SourceKind::ClaudeCode, cp.to_string_lossy().to_string()))
            } else {
                None
            }
        }
    }
}

impl SessionCandidate {
    fn display_label(&self) -> String {
        match self {
            Self::ClaudeFile(p)
            | Self::OpenCodeFile(p)
            | Self::AntigravityFile(p)
            | Self::GrokFile(p)
            | Self::CursorFile(p) => p.display().to_string(),
            Self::CodexFiles(paths) => paths
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", "),
            Self::CodexSession {
                session_id,
                rollout_hint: Some(p),
            } => format!("codex:{session_id} ({})", p.display()),
            Self::CodexSession {
                session_id,
                rollout_hint: None,
            } => format!("codex:{session_id}"),
            Self::OpenCodeSession(session_id) => format!("opencode:{session_id}"),
            Self::AntigravitySession(session_id) => format!("antigravity:{session_id}"),
            Self::GrokSession(session_id) => format!("grok-build:{session_id}"),
            Self::CursorSession(session_id) => format!("cursor:{session_id}"),
        }
    }
}

fn load_candidate_session(
    cfgs: &SourceConfigs,
    candidate: &SessionCandidate,
) -> Result<CanonicalSession> {
    match candidate {
        SessionCandidate::ClaudeFile(p) => {
            t3_importer::claude::load_session_from_path(&cfgs.claude, p)
        }
        SessionCandidate::CodexFiles(paths) => {
            t3_importer::codex::load_session_from_paths(&cfgs.codex, paths)
        }
        SessionCandidate::CodexSession {
            session_id,
            rollout_hint,
        } => {
            t3_importer::codex::load_session_by_id(&cfgs.codex, session_id, rollout_hint.as_deref())
        }
        SessionCandidate::OpenCodeSession(session_id) => {
            t3_importer::opencode::load_session_by_id(&cfgs.opencode, session_id)
        }
        SessionCandidate::OpenCodeFile(p) => {
            t3_importer::opencode::load_session_from_path(&cfgs.opencode, p)
        }
        SessionCandidate::AntigravitySession(session_id) => {
            t3_importer::antigravity::load_session_by_id(&cfgs.antigravity, session_id)
        }
        SessionCandidate::AntigravityFile(p) => {
            t3_importer::antigravity::load_session_from_path(&cfgs.antigravity, p)
        }
        SessionCandidate::GrokSession(session_id) => {
            t3_importer::grok::load_session_by_id(&cfgs.grok, session_id)
        }
        SessionCandidate::GrokFile(p) => t3_importer::grok::load_session_from_path(&cfgs.grok, p),
        SessionCandidate::CursorSession(session_id) => {
            t3_importer::cursor::load_session_by_id(&cfgs.cursor, session_id)
        }
        SessionCandidate::CursorFile(p) => {
            t3_importer::cursor::load_session_from_path(&cfgs.cursor, p)
        }
    }
}

fn discovered_to_candidate(d: DiscoveredSession) -> SessionCandidate {
    match d.source {
        SourceKind::ClaudeCode => SessionCandidate::ClaudeFile(d.transcript_path),
        SourceKind::Codex => {
            let rollout_hint =
                is_regular_non_symlink_file(&d.transcript_path).then_some(d.transcript_path);
            SessionCandidate::CodexSession {
                session_id: d.native_session_id,
                rollout_hint,
            }
        }
        SourceKind::OpenCode => SessionCandidate::OpenCodeSession(d.native_session_id),
        SourceKind::Antigravity => SessionCandidate::AntigravitySession(d.native_session_id),
        SourceKind::GrokBuild => SessionCandidate::GrokSession(d.native_session_id),
        SourceKind::Cursor => SessionCandidate::CursorSession(d.native_session_id),
    }
}

/// Resolves candidate sessions across selected sources and pre-filters already-skipped sessions
/// by fast ID/metadata classification BEFORE opening multi-gigabyte JSONL or SQLite histories!
fn select_candidates(
    cfgs: &SourceConfigs,
    existing: &ExistingT3State,
    sel: &SelectionArgs,
) -> Result<(Vec<SessionCandidate>, bool, usize)> {
    let sources = ensure_sources_implemented(sel.source)?;

    let explicit = !sel.sessions.is_empty() || !sel.files.is_empty();
    if !sel.all && !explicit && sel.project.is_none() {
        bail!("specify `--all`, `--project <path>`, `--session <id>`, or `--file <path>`");
    }

    let mut candidates: Vec<SessionCandidate> = Vec::new();
    let mut prefiltered_skips = 0usize;

    for f in &sel.files {
        if !f.is_file() {
            bail!("transcript file not found: {}", f.display());
        }
        let use_cursor = sel.source == SourceArg::Cursor
            || (matches!(sel.source, SourceArg::Claude | SourceArg::All)
                && looks_like_cursor_file(f));
        let use_grok = !use_cursor
            && (sel.source == SourceArg::GrokBuild
                || (matches!(sel.source, SourceArg::Claude | SourceArg::All)
                    && looks_like_grok_file(f)));
        let use_antigravity = !use_cursor
            && !use_grok
            && (sel.source == SourceArg::Antigravity
                || (matches!(sel.source, SourceArg::Claude | SourceArg::All)
                    && looks_like_antigravity_transcript(f)));
        let use_opencode = !use_cursor
            && !use_grok
            && !use_antigravity
            && (sel.source == SourceArg::Opencode
                || (matches!(sel.source, SourceArg::Claude | SourceArg::All)
                    && looks_like_opencode_file(f)));
        let use_codex = !use_cursor
            && !use_grok
            && !use_antigravity
            && !use_opencode
            && (sel.source == SourceArg::Codex
                || (matches!(sel.source, SourceArg::Claude | SourceArg::All)
                    && looks_like_codex_rollout(f)));
        if use_cursor {
            candidates.push(SessionCandidate::CursorFile(f.clone()));
        } else if use_grok {
            candidates.push(SessionCandidate::GrokFile(f.clone()));
        } else if use_antigravity {
            candidates.push(SessionCandidate::AntigravityFile(f.clone()));
        } else if use_opencode {
            candidates.push(SessionCandidate::OpenCodeFile(f.clone()));
        } else if use_codex {
            if let Some(sid) = probe_rollout_session_key(f)
                && let Some(SessionCandidate::CodexFiles(existing_group)) =
                    candidates.iter_mut().find(|c| {
                        matches!(c, SessionCandidate::CodexFiles(_))
                            && candidate_dedup_key(c).as_ref().map(|(_, s)| s.as_str())
                                == Some(sid.as_str())
                    })
            {
                if !existing_group.contains(f) {
                    existing_group.push(f.clone());
                }
            } else {
                candidates.push(SessionCandidate::CodexFiles(vec![f.clone()]));
            }
        } else {
            candidates.push(SessionCandidate::ClaudeFile(f.clone()));
        }
    }

    if sel.all || !sel.sessions.is_empty() || sel.project.is_some() {
        let discovered = discover_for_sources(&sources, cfgs)?;
        if !sel.sessions.is_empty() {
            for wanted in &sel.sessions {
                let matches: Vec<DiscoveredSession> = discovered
                    .iter()
                    .filter(|d| d.native_session_id.as_str() == wanted.as_str())
                    .cloned()
                    .collect();
                if matches.is_empty() {
                    bail!(
                        "session `{wanted}` not found in selected source(s) `{}`",
                        source_arg_label(sel.source)
                    );
                }
                for d in matches {
                    candidates.push(discovered_to_candidate(d));
                }
            }
        } else {
            for d in discovered {
                if let Some(ref proj_filter) = sel.project
                    && !d.cwd.as_ref().is_some_and(|c| c.starts_with(proj_filter))
                {
                    continue;
                }
                let state = existing.classify_thread(d.source, &d.native_session_id);
                let skip_fast = match state {
                    ThreadState::T3Owned { .. } | ThreadState::Deleted { .. } => true,
                    ThreadState::Absent => {
                        (d.is_external_mirror && !sel.include_external_mirrors)
                            || (d.entrypoint.is_t3_originated() && !sel.include_t3_originated)
                    }
                    ThreadState::Imported { .. } | ThreadState::Continued { .. } => false,
                };
                if skip_fast {
                    prefiltered_skips += 1;
                    continue;
                }
                candidates.push(discovered_to_candidate(d));
            }
        }
    }

    candidates.sort();
    candidates.dedup();
    let mut seen_session_keys: HashSet<(SourceKind, String)> = HashSet::new();
    candidates.retain(|cand| match candidate_dedup_key(cand) {
        Some(k) => seen_session_keys.insert(k),
        None => true,
    });
    Ok((candidates, explicit, prefiltered_skips))
}

fn cmd_plan(
    t3_paths: &T3Paths,
    cfgs: &SourceConfigs,
    args: &SelectionArgs,
    as_json: bool,
) -> Result<()> {
    let conn = open_readonly(t3_paths)?;
    let schema = check_schema_compatible(&conn, false)?;
    let existing = ExistingT3State::load_summary(&conn)?;
    let (candidates, explicit, prefiltered_skips) = select_candidates(cfgs, &existing, args)?;

    let opts = PlanOptions {
        include_t3_originated: args.include_t3_originated,
        include_external_mirrors: args.include_external_mirrors,
        explicit_selection: explicit,
        import_settings: !args.no_settings,
        import_artifacts: !args.no_artifacts,
    };

    let mut plans: Vec<SessionPlan> = Vec::with_capacity(candidates.len());
    let mut seen_sessions: HashSet<(SourceKind, String)> = HashSet::new();
    let mut skipped_empty = 0usize;
    for cand in &candidates {
        let s = match load_candidate_session(cfgs, cand) {
            Ok(s) => s,
            Err(err) if !explicit && err.downcast_ref::<NoImportableTurnsError>().is_some() => {
                skipped_empty += 1;
                continue;
            }
            Err(err) => return Err(err),
        };
        if !seen_sessions.insert((s.source, s.native_session_id.as_str().to_string())) {
            continue;
        }
        let mut sp = plan_session(&s, &existing, &opts);
        for sw in &schema.warnings {
            if !sp.warnings.contains(sw) {
                sp.warnings.push(sw.clone());
            }
        }
        plans.push(sp);
    }

    if as_json {
        println!("{}", serde_json::to_string_pretty(&plans)?);
    } else {
        for w in &schema.warnings {
            eprintln!("WARN: {w}");
        }
        if prefiltered_skips > 0 || skipped_empty > 0 {
            println!(
                "Pre-filtered {} already-in-T3 / deleted / unmatched-t3-originated / external-mirror / empty session(s).",
                prefiltered_skips + skipped_empty
            );
        }
        println!(
            "{:<11} {:<38} {:<22} {:<6} {:<6} {:<5} {:<5} TITLE",
            "SOURCE", "SESSION ID", "ACTION", "TURNS", "ITEMS", "ATTS", "ARTS"
        );
        for p in &plans {
            println!(
                "{:<11} {:<38} {:<22} {:<6} {:<6} {:<5} {:<5} {}",
                p.source.slug(),
                sanitize_terminal(p.native_session_id.as_str()),
                p.action.label(),
                p.turn_count,
                p.item_count,
                p.attachment_count,
                p.sidecar_artifact_count,
                sanitize_terminal(&p.thread_title),
            );
            for w in &p.warnings {
                if !schema.warnings.contains(w) {
                    eprintln!("  WARN: {}", sanitize_terminal(w));
                }
            }
        }
    }

    Ok(())
}

#[derive(Debug, Serialize)]
struct ApplyErrorEntry {
    path: String,
    error: String,
}

#[derive(Debug, Serialize)]
struct ApplySummaryOutput {
    dry_run: bool,
    mode: ApplyMode,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    schema_warnings: Vec<String>,
    backup_dir: Option<String>,
    prefiltered_skips: usize,
    total_sessions: usize,
    created: usize,
    updated: usize,
    noop: usize,
    skipped: usize,
    partial: usize,
    failed: usize,
    totals: ApplyMetrics,
    results: Vec<ApplyResult>,
    errors: Vec<ApplyErrorEntry>,
}

fn cmd_apply(
    t3_paths: &T3Paths,
    cfgs: &SourceConfigs,
    args: &t3_importer::cli::ApplyArgs,
    as_json: bool,
) -> Result<()> {
    let (_session_guard, mode) = if args.dry_run {
        (None, detect_apply_mode(t3_paths))
    } else {
        let guard = ApplySessionGuard::acquire(t3_paths, args.offline_only)?;
        let m = guard.mode();
        (Some(guard), m)
    };

    // Validate database existence and schema compatibility BEFORE creating backups or mutating files!
    let mut conn = if args.dry_run {
        open_readonly(t3_paths)?
    } else {
        open_readwrite_for_mode(t3_paths, mode)?
    };

    let allow_untested = args.dry_run || args.allow_untested_schema;
    let schema = check_schema_with_policy(&conn, args.strict_schema, allow_untested)?;
    if !as_json {
        for w in &schema.warnings {
            eprintln!("WARN: {w}");
        }
    }

    let backup_dir = if !args.dry_run {
        if let Some(dir) = &args.backup {
            Some(backup_database(t3_paths, dir, mode)?.display().to_string())
        } else {
            None
        }
    } else {
        None
    };

    let mut existing = ExistingT3State::load_summary(&conn)?;
    let (candidates, explicit, prefiltered_skips) =
        select_candidates(cfgs, &existing, &args.selection)?;
    let opts = PlanOptions {
        include_t3_originated: args.selection.include_t3_originated,
        include_external_mirrors: args.selection.include_external_mirrors,
        explicit_selection: explicit,
        import_settings: !args.selection.no_settings,
        import_artifacts: !args.selection.no_artifacts,
    };

    let mut results = Vec::with_capacity(candidates.len());
    let mut errors = Vec::new();
    let mut totals = ApplyMetrics::default();
    let mut created = 0usize;
    let mut updated = 0usize;
    let mut noop = 0usize;
    let mut skipped = 0usize;
    let mut partial = 0usize;
    let mut seen_sessions: HashSet<(SourceKind, String)> = HashSet::new();

    // Stream one session at a time so memory stays bounded and one bad file doesn't abort the batch.
    for (idx, cand) in candidates.iter().enumerate() {
        if !args.dry_run && mode == ApplyMode::Online && idx > 0 {
            // Yield briefly between sessions in online mode so active T3 turns get immediate SQLite write slots.
            std::thread::sleep(Duration::from_millis(20));
        }

        let session = match load_candidate_session(cfgs, cand) {
            Ok(s) => s,
            Err(err) if !explicit && err.downcast_ref::<NoImportableTurnsError>().is_some() => {
                skipped += 1;
                continue;
            }
            Err(err) => {
                errors.push(ApplyErrorEntry {
                    path: cand.display_label(),
                    error: format!("{err:#}"),
                });
                continue;
            }
        };
        if !seen_sessions.insert((
            session.source,
            session.native_session_id.as_str().to_string(),
        )) {
            continue;
        }

        if idx > 0 {
            existing.refresh_for_session(
                &conn,
                session.source,
                &session.native_session_id,
                &session.project_root,
            )?;
        }
        let plan = plan_session(&session, &existing, &opts);

        match apply_session_with_policy(
            &mut conn,
            t3_paths,
            &session,
            &plan,
            &opts,
            args.dry_run,
            mode,
            args.strict_schema,
            allow_untested,
        ) {
            Ok(res) => {
                let _ = existing.refresh_for_session(
                    &conn,
                    session.source,
                    &session.native_session_id,
                    &session.project_root,
                );
                totals.merge(&res.metrics);
                match res.effective_action.as_str() {
                    "created" => created += 1,
                    "updated" => updated += 1,
                    "noop" => noop += 1,
                    act if act.starts_with("partial_") => partial += 1,
                    _ => skipped += 1,
                }
                results.push(res);
            }
            Err(err) => {
                errors.push(ApplyErrorEntry {
                    path: cand.display_label(),
                    error: format!("{err:#}"),
                });
            }
        }
    }

    let failed = errors.len();
    let summary = ApplySummaryOutput {
        dry_run: args.dry_run,
        mode,
        schema_warnings: schema.warnings.clone(),
        backup_dir,
        prefiltered_skips,
        total_sessions: candidates.len(),
        created,
        updated,
        noop,
        skipped,
        partial,
        failed,
        totals,
        results,
        errors,
    };

    if as_json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        if let Some(b) = &summary.backup_dir {
            println!("Backup created at: {}", sanitize_terminal(b));
        }
        println!(
            "{} [{}] complete: {} created, {} updated, {} noop, {} skipped (+{} pre-filtered), {} partial, {} failed (runs={}, messages={}, items={}, nodes={}, plans={}, subagents={}, child_threads={}, attachments={}, artifacts={}, pruned={})",
            if summary.dry_run { "Dry-run" } else { "Apply" },
            summary.mode.as_str(),
            summary.created,
            summary.updated,
            summary.noop,
            summary.skipped,
            summary.prefiltered_skips,
            summary.partial,
            summary.failed,
            summary.totals.runs_written,
            summary.totals.messages_written,
            summary.totals.turn_items_written,
            summary.totals.nodes_written,
            summary.totals.plans_written,
            summary.totals.subagents_written,
            summary.totals.child_threads_written,
            summary.totals.attachments_written,
            summary.totals.artifacts_copied,
            summary.totals.stale_rows_pruned,
        );
        if !summary.dry_run
            && summary.mode == ApplyMode::Online
            && (summary.created > 0 || summary.updated > 0)
        {
            let notified_all = summary
                .results
                .iter()
                .filter(|r| r.effective_action == "created" || r.effective_action == "updated")
                .all(|r| r.live_notified == Some(true));
            if notified_all {
                println!(
                    "Note: imported online and published live to the running T3 Code server (active sessions untouched)."
                );
            } else {
                println!(
                    "Note: imported online while T3 Code is running (some live notifications warned; see details below)."
                );
            }
        }
        for r in &summary.results {
            println!(
                "  - [{}] {} -> {} [{}] ({})",
                r.plan.source.slug(),
                sanitize_terminal(r.plan.native_session_id.as_str()),
                sanitize_terminal(r.plan.target_thread_id.as_str()),
                r.effective_action,
                sanitize_terminal(&r.plan.thread_title),
            );
            for w in &r.warnings {
                eprintln!("    WARN: {}", sanitize_terminal(w));
            }
        }
        for e in &summary.errors {
            eprintln!(
                "  ! {}: {}",
                sanitize_terminal(&e.path),
                sanitize_terminal(&e.error)
            );
        }
    }

    if failed > 0 || partial > 0 {
        bail!(
            "{} session(s) failed and {} session(s) partially aborted mid-import",
            failed,
            partial
        );
    }

    Ok(())
}

fn cmd_verify(t3_paths: &T3Paths, as_json: bool) -> Result<()> {
    let conn = open_readonly(t3_paths)?;
    let schema = check_schema_compatible(&conn, false)?;
    let mut report = verify_imported_state(&conn, t3_paths)?;
    for sw in &schema.warnings {
        report.issues.push(t3_importer::t3::verify::VerifyIssue {
            severity: "warning".into(),
            scope: "schema".into(),
            message: sw.clone(),
        });
    }

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Verify {}: {} projects, {} threads (+{} subagent threads), {} runs, {} messages, {} items, {} attachments, fts5={}",
            if report.is_clean() { "PASS" } else { "FAIL" },
            report.imported_projects,
            report.imported_threads,
            report.imported_subagent_threads,
            report.imported_runs,
            report.imported_messages,
            report.imported_turn_items,
            report.checked_attachments,
            if report.fts5_ok { "ok" } else { "error" },
        );
        for issue in &report.issues {
            println!("  [{}] {}: {}", issue.severity, issue.scope, issue.message);
        }
    }

    if !report.is_clean() {
        bail!("verification failed with {} issue(s)", report.issues.len());
    }
    Ok(())
}
