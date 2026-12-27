use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Serialize;

use t3_importer::claude::jsonl::NoImportableTurnsError;
use t3_importer::claude::{ClaudeSourceConfig, discover_sessions, load_session_from_path};
use t3_importer::cli::{Cli, Commands, ScanArgs, SelectionArgs};
use t3_importer::model::{DiscoveredSession, SourceKind, ThreadState};
use t3_importer::plan::{PlanOptions, SessionPlan, plan_session};
use t3_importer::t3::read::ExistingT3State;
use t3_importer::t3::verify::verify_imported_state;
use t3_importer::t3::write::{ApplyMetrics, ApplyResult, apply_session_with_policy};
use t3_importer::t3::{
    ApplyMode, ApplySessionGuard, T3Paths, backup_database, check_schema_compatible,
    check_schema_with_policy, detect_apply_mode, open_readonly, open_readwrite_for_mode,
};

/// Strips terminal control characters (ANSI CSI/OSC escapes, BEL, CR, etc.) when printing
/// untrusted session titles, IDs, or workspace paths to human terminal stdout/stderr.
fn sanitize_terminal(raw: &str) -> String {
    raw.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let t3_paths = match cli.t3_home {
        Some(dir) => T3Paths::from_base_dir(dir),
        None => T3Paths::default_paths()?,
    };
    let claude_cfg = match cli.claude_home {
        Some(dir) => ClaudeSourceConfig::from_claude_home(dir),
        None => ClaudeSourceConfig::default_paths()?,
    };

    match cli.command {
        Commands::Scan(args) => cmd_scan(&t3_paths, &claude_cfg, &args, cli.json),
        Commands::Plan(args) => cmd_plan(&t3_paths, &claude_cfg, &args, cli.json),
        Commands::Apply(args) => cmd_apply(&t3_paths, &claude_cfg, &args, cli.json),
        Commands::Verify => cmd_verify(&t3_paths, cli.json),
    }
}

#[derive(Debug, Serialize)]
struct ScanRow {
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
    source: SourceKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    schema_warnings: Vec<String>,
    total_discovered: usize,
    importable: usize,
    updatable: usize,
    continued: usize,
    already_in_t3: usize,
    deleted_in_t3: usize,
    unmatched_t3_entrypoint: usize,
    rows: Vec<ScanRow>,
}

fn ensure_source_implemented(source: SourceKind) -> Result<()> {
    if !source.is_implemented() {
        bail!(
            "source `{}` is modeled in the domain IR but not yet implemented (v1 supports `--source claude`; Codex, OpenCode, Antigravity, and Grok Build are planned next)",
            source
        );
    }
    Ok(())
}

fn cmd_scan(
    t3_paths: &T3Paths,
    claude_cfg: &ClaudeSourceConfig,
    args: &ScanArgs,
    as_json: bool,
) -> Result<()> {
    let source = args.source.to_source_kind();
    ensure_source_implemented(source)?;

    let conn = open_readonly(t3_paths)?;
    let schema = check_schema_compatible(&conn, false)?;
    let existing = ExistingT3State::load_summary(&conn)?;

    let mut discovered = discover_sessions(claude_cfg)?;
    if let Some(proj_filter) = &args.project {
        discovered.retain(|s| s.cwd.as_ref().is_some_and(|c| c.starts_with(proj_filter)));
    }

    let mut out = ScanOutput {
        source,
        schema_warnings: schema.warnings.clone(),
        total_discovered: discovered.len(),
        importable: 0,
        updatable: 0,
        continued: 0,
        already_in_t3: 0,
        deleted_in_t3: 0,
        unmatched_t3_entrypoint: 0,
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
                if s.entrypoint.is_t3_originated() {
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
                session_id: s.native_session_id.into_inner(),
                status,
                entrypoint: format!("{:?}", s.entrypoint).to_lowercase(),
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
        println!(
            "Scanned {} Claude Code sessions: {} importable, {} updatable, {} continued, {} already in T3, {} deleted, {} unmatched t3-code entrypoint",
            out.total_discovered,
            out.importable,
            out.updatable,
            out.continued,
            out.already_in_t3,
            out.deleted_in_t3,
            out.unmatched_t3_entrypoint,
        );
        if !out.rows.is_empty() {
            println!();
            println!(
                "{:<38} {:<24} {:<10} {:<8} TITLE / CWD",
                "SESSION ID", "STATUS", "ENTRY", "SUBAGTS"
            );
            for r in &out.rows {
                println!(
                    "{:<38} {:<24} {:<10} {:<8} {} ({})",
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

/// Resolves candidate transcript paths and pre-filters already-skipped sessions by fast ID/header
/// classification BEFORE opening multi-gigabyte JSONL files!
fn select_candidate_paths(
    claude_cfg: &ClaudeSourceConfig,
    existing: &ExistingT3State,
    sel: &SelectionArgs,
) -> Result<(Vec<PathBuf>, bool, usize)> {
    let source = sel.source.to_source_kind();
    ensure_source_implemented(source)?;

    let explicit = !sel.sessions.is_empty() || !sel.files.is_empty();
    if !sel.all && !explicit && sel.project.is_none() {
        bail!("specify `--all`, `--project <path>`, `--session <id>`, or `--file <path>`");
    }

    let mut paths_to_load: Vec<PathBuf> = Vec::new();
    let mut prefiltered_skips = 0usize;

    for f in &sel.files {
        if !f.is_file() {
            bail!("transcript file not found: {}", f.display());
        }
        paths_to_load.push(f.clone());
    }

    if sel.all || !sel.sessions.is_empty() || sel.project.is_some() {
        let discovered: Vec<DiscoveredSession> = discover_sessions(claude_cfg)?;
        if !sel.sessions.is_empty() {
            for wanted in &sel.sessions {
                let found = discovered
                    .iter()
                    .find(|d| d.native_session_id.as_str() == wanted.as_str())
                    .with_context(|| {
                        format!(
                            "session `{wanted}` not found under {}",
                            claude_cfg.projects_dir().display()
                        )
                    })?;
                paths_to_load.push(found.transcript_path.clone());
            }
        } else {
            for d in discovered {
                if let Some(ref proj_filter) = sel.project
                    && !d.cwd.as_ref().is_some_and(|c| c.starts_with(proj_filter))
                {
                    continue;
                }
                // Fast pre-filter for `--all` / `--project` so we never parse 50+ GB of already-tracked T3 sessions!
                let state = existing.classify_thread(d.source, &d.native_session_id);
                let skip_fast = match state {
                    ThreadState::T3Owned { .. } | ThreadState::Deleted { .. } => true,
                    ThreadState::Absent => {
                        d.entrypoint.is_t3_originated() && !sel.include_t3_originated
                    }
                    ThreadState::Imported { .. } | ThreadState::Continued { .. } => false,
                };
                if skip_fast {
                    prefiltered_skips += 1;
                    continue;
                }
                paths_to_load.push(d.transcript_path);
            }
        }
    }

    paths_to_load.sort();
    paths_to_load.dedup();
    Ok((paths_to_load, explicit, prefiltered_skips))
}

fn cmd_plan(
    t3_paths: &T3Paths,
    claude_cfg: &ClaudeSourceConfig,
    args: &SelectionArgs,
    as_json: bool,
) -> Result<()> {
    let conn = open_readonly(t3_paths)?;
    let schema = check_schema_compatible(&conn, false)?;
    let existing = ExistingT3State::load_summary(&conn)?;
    let (paths_to_load, explicit, prefiltered_skips) =
        select_candidate_paths(claude_cfg, &existing, args)?;

    let opts = PlanOptions {
        include_t3_originated: args.include_t3_originated,
        explicit_selection: explicit,
        import_settings: !args.no_settings,
        import_artifacts: !args.no_artifacts,
    };

    let mut plans: Vec<SessionPlan> = Vec::with_capacity(paths_to_load.len());
    let mut skipped_empty = 0usize;
    for p in paths_to_load {
        let s = match load_session_from_path(claude_cfg, &p) {
            Ok(s) => s,
            Err(err) if !explicit && err.downcast_ref::<NoImportableTurnsError>().is_some() => {
                skipped_empty += 1;
                continue;
            }
            Err(err) => return Err(err),
        };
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
                "Pre-filtered {} already-in-T3 / deleted / unmatched-t3-entrypoint / empty session(s).",
                prefiltered_skips + skipped_empty
            );
        }
        println!(
            "{:<38} {:<20} {:<6} {:<6} {:<5} {:<5} TITLE",
            "SESSION ID", "ACTION", "TURNS", "ITEMS", "ATTS", "ARTS"
        );
        for p in &plans {
            println!(
                "{:<38} {:<20} {:<6} {:<6} {:<5} {:<5} {}",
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
    claude_cfg: &ClaudeSourceConfig,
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
    let (paths_to_load, explicit, prefiltered_skips) =
        select_candidate_paths(claude_cfg, &existing, &args.selection)?;
    let opts = PlanOptions {
        include_t3_originated: args.selection.include_t3_originated,
        explicit_selection: explicit,
        import_settings: !args.selection.no_settings,
        import_artifacts: !args.selection.no_artifacts,
    };

    let mut results = Vec::with_capacity(paths_to_load.len());
    let mut errors = Vec::new();
    let mut totals = ApplyMetrics::default();
    let mut created = 0usize;
    let mut updated = 0usize;
    let mut noop = 0usize;
    let mut skipped = 0usize;
    let mut partial = 0usize;

    // Stream one session at a time so memory stays bounded and one bad file doesn't abort the batch.
    for (idx, path) in paths_to_load.iter().enumerate() {
        if !args.dry_run && mode == ApplyMode::Online && idx > 0 {
            // Yield briefly between sessions in online mode so active T3 turns get immediate SQLite write slots.
            std::thread::sleep(Duration::from_millis(20));
        }

        let session = match load_session_from_path(claude_cfg, path) {
            Ok(s) => s,
            Err(err) if !explicit && err.downcast_ref::<NoImportableTurnsError>().is_some() => {
                skipped += 1;
                continue;
            }
            Err(err) => {
                errors.push(ApplyErrorEntry {
                    path: path.display().to_string(),
                    error: format!("{err:#}"),
                });
                continue;
            }
        };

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
                    path: path.display().to_string(),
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
        total_sessions: paths_to_load.len(),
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
                "  - {} -> {} [{}] ({})",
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
