use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

use crate::model::SourceKind;

#[derive(Debug, Parser)]
#[command(
    name = "t3-importer",
    version,
    about = "Full-fidelity, idempotent importer of Claude Code (and future AI agent) sessions into T3 Code"
)]
pub struct Cli {
    /// Override T3 Code base directory (default: $T3CODE_HOME or ~/.t3).
    #[arg(long, global = true, env = "T3CODE_HOME")]
    pub t3_home: Option<PathBuf>,

    /// Override Claude Code home directory (default: $CLAUDE_CONFIG_DIR or ~/.claude).
    #[arg(long, global = true)]
    pub claude_home: Option<PathBuf>,

    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    pub json: bool,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum SourceArg {
    Claude,
    Codex,
    Opencode,
    Antigravity,
    GrokBuild,
}

impl SourceArg {
    pub fn to_source_kind(self) -> SourceKind {
        match self {
            Self::Claude => SourceKind::ClaudeCode,
            Self::Codex => SourceKind::Codex,
            Self::Opencode => SourceKind::OpenCode,
            Self::Antigravity => SourceKind::Antigravity,
            Self::GrokBuild => SourceKind::GrokBuild,
        }
    }
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Discover source sessions on disk and classify each against T3 Code's statev2.sqlite (read-only, safe live).
    Scan(ScanArgs),
    /// Build a full reconciliation plan without mutating T3 Code (read-only, safe live).
    Plan(SelectionArgs),
    /// Import or incrementally update selected sessions into T3 Code (works online while T3 Code is running, or offline with --offline-only).
    Apply(ApplyArgs),
    /// Verify structural integrity of all imported projects, threads, counts, positions, FTS5, and attachments (read-only).
    Verify,
}

#[derive(Debug, Args)]
pub struct ScanArgs {
    /// Source agent to scan.
    #[arg(long, value_enum, default_value_t = SourceArg::Claude)]
    pub source: SourceArg,

    /// Filter to sessions whose project cwd matches or starts with this path.
    #[arg(long)]
    pub project: Option<PathBuf>,

    /// Include sessions already tracked in T3 Code in the output table.
    #[arg(long)]
    pub show_all: bool,
}

#[derive(Debug, Args, Clone)]
pub struct SelectionArgs {
    /// Source agent to import from.
    #[arg(long, value_enum, default_value_t = SourceArg::Claude)]
    pub source: SourceArg,

    /// Import all eligible sessions discovered for the source.
    #[arg(long)]
    pub all: bool,

    /// Specific native session ID(s) to import (repeatable).
    #[arg(long = "session", value_name = "SESSION_ID")]
    pub sessions: Vec<String>,

    /// Explicit transcript JSONL file path(s) to import (repeatable).
    #[arg(long = "file", value_name = "PATH")]
    pub files: Vec<PathBuf>,

    /// Filter discovered sessions by project path prefix.
    #[arg(long)]
    pub project: Option<PathBuf>,

    /// Also import unmatched sessions whose entrypoint is `t3-code`.
    #[arg(long)]
    pub include_t3_originated: bool,

    /// Skip merging per-project settings into T3 Code's settings.json.
    #[arg(long)]
    pub no_settings: bool,

    /// Skip copying sidecar artifacts (scratchpad, plans, tool-results, file-history).
    #[arg(long)]
    pub no_artifacts: bool,
}

#[derive(Debug, Args)]
pub struct ApplyArgs {
    #[command(flatten)]
    pub selection: SelectionArgs,

    /// Simulate the entire apply pass without acquiring the exclusive lock or mutating any files/DB.
    #[arg(long)]
    pub dry_run: bool,

    /// Refuse to proceed if T3 Code's database migration version differs from the tested version (188).
    #[arg(long)]
    pub strict_schema: bool,

    /// Permit `apply` to write against T3 Code database schemas newer than the tested migration (188).
    #[arg(long)]
    pub allow_untested_schema: bool,

    /// Create a WAL-safe backup (instant APFS clone when available, or SQLite online backup) of statev2.sqlite into this directory before writing.
    #[arg(long, value_name = "DIR")]
    pub backup: Option<PathBuf>,

    /// Refuse to write while T3 Code is running (require the exclusive server-owner.sqlite lock).
    #[arg(long)]
    pub offline_only: bool,
}
