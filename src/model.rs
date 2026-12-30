use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

macro_rules! branded_string {
    ($name:ident) => {
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            pub fn new(value: impl Into<String>) -> Result<Self, DomainError> {
                let s = value.into();
                if s.trim().is_empty() {
                    return Err(DomainError::EmptyIdentifier(stringify!($name)));
                }
                Ok(Self(s))
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn into_inner(self) -> String {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl AsRef<str> for $name {
            fn as_ref(&self) -> &str {
                &self.0
            }
        }
    };
}

#[derive(Debug, thiserror::Error)]
pub enum DomainError {
    #[error("identifier {0} must not be empty")]
    EmptyIdentifier(&'static str),
    #[error("invalid session identifier `{0}`")]
    InvalidSessionId(String),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NativeSessionId(String);

impl NativeSessionId {
    pub fn new(value: impl Into<String>) -> Result<Self, DomainError> {
        let s = value.into();
        if s.trim().is_empty() {
            return Err(DomainError::EmptyIdentifier("NativeSessionId"));
        }
        if s != s.trim()
            || s == "."
            || s == ".."
            || s.len() > 200
            || s.chars()
                .any(|c| matches!(c, '/' | '\\' | ':' | '\0') || c.is_control())
        {
            return Err(DomainError::InvalidSessionId(s));
        }
        Ok(Self(s))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_inner(self) -> String {
        self.0
    }
}

impl fmt::Display for NativeSessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for NativeSessionId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}
branded_string!(T3ProjectId);
branded_string!(T3ThreadId);
branded_string!(T3RunId);
branded_string!(T3AttemptId);
branded_string!(T3NodeId);
branded_string!(T3MessageId);
branded_string!(T3TurnItemId);
branded_string!(T3ProviderSessionId);
branded_string!(T3ProviderThreadId);
branded_string!(T3ProviderTurnId);
branded_string!(T3PlanId);
branded_string!(T3SubagentId);
branded_string!(T3AttachmentId);
branded_string!(ContentSha256);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SourceKind {
    ClaudeCode,
    Codex,
    OpenCode,
    Antigravity,
    GrokBuild,
    Cursor,
}

impl SourceKind {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ClaudeCode => "claude",
            Self::Codex => "codex",
            Self::OpenCode => "opencode",
            Self::Antigravity => "antigravity",
            Self::GrokBuild => "grok-build",
            Self::Cursor => "cursor",
        }
    }

    pub const fn t3_driver(self) -> &'static str {
        match self {
            Self::ClaudeCode => "claudeAgent",
            Self::Codex => "codex",
            Self::OpenCode => "opencode",
            Self::Antigravity => "antigravity",
            Self::GrokBuild => "grok",
            Self::Cursor => "cursor",
        }
    }

    pub const fn is_implemented(self) -> bool {
        matches!(
            self,
            Self::ClaudeCode
                | Self::Codex
                | Self::OpenCode
                | Self::Antigravity
                | Self::GrokBuild
                | Self::Cursor
        )
    }
}

impl fmt::Display for SourceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThreadState {
    Absent,
    Imported {
        thread_id: T3ThreadId,
        existing_run_ids: Vec<T3RunId>,
        existing_item_count: usize,
        user_renamed_title: bool,
    },
    Continued {
        thread_id: T3ThreadId,
        importer_run_count: usize,
        native_t3_run_count: usize,
    },
    T3Owned {
        thread_id: T3ThreadId,
    },
    Deleted {
        thread_id: T3ThreadId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntrypointKind {
    Cli,
    SdkCli,
    T3Code,
    Other(String),
    Unknown,
}

impl EntrypointKind {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            Some("cli") => Self::Cli,
            Some("sdk-cli") => Self::SdkCli,
            Some("t3-code") => Self::T3Code,
            Some(other) => Self::Other(other.to_string()),
            None => Self::Unknown,
        }
    }

    pub fn is_t3_originated(&self) -> bool {
        matches!(self, Self::T3Code)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredSession {
    pub source: SourceKind,
    pub native_session_id: NativeSessionId,
    pub transcript_path: PathBuf,
    pub project_slug: String,
    pub cwd: Option<PathBuf>,
    pub title: Option<String>,
    pub entrypoint: EntrypointKind,
    #[serde(default)]
    pub is_external_mirror: bool,
    pub file_bytes: u64,
    pub modified_at: Option<DateTime<Utc>>,
    pub subagent_count: usize,
    pub tool_result_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelOption {
    pub id: String,
    pub value: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSelection {
    pub instance_id: String,
    pub model: String,
    pub options: Vec<ModelOption>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PullRequestRef {
    pub number: u64,
    pub url: String,
    pub repository: String,
    pub linked_at: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_input_tokens: u64,
    pub cache_creation_tokens: u64,
    pub reasoning_tokens: u64,
    pub max_context_tokens: u64,
    pub models: Vec<String>,
}

impl TokenUsage {
    pub fn used_context_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.cached_input_tokens)
            .saturating_add(self.cache_creation_tokens)
            .saturating_add(self.output_tokens)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RuntimeMode {
    ApprovalRequired,
    AutoAcceptEdits,
    FullAccess,
}

impl RuntimeMode {
    pub const fn as_t3_str(self) -> &'static str {
        match self {
            Self::ApprovalRequired => "approval-required",
            Self::AutoAcceptEdits => "auto-accept-edits",
            Self::FullAccess => "full-access",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InteractionMode {
    Default,
    Plan,
}

impl InteractionMode {
    pub const fn as_t3_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Plan => "plan",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalSession {
    pub source: SourceKind,
    pub native_session_id: NativeSessionId,
    pub transcript_path: PathBuf,
    pub project_root: PathBuf,
    pub project_title: String,
    pub worktree_path: Option<PathBuf>,
    pub git_branch: Option<String>,
    pub title: String,
    pub has_explicit_title: bool,
    pub entrypoint: EntrypointKind,
    #[serde(default)]
    pub is_external_mirror: bool,
    pub runtime_mode: RuntimeMode,
    pub interaction_mode: InteractionMode,
    pub model_selection: ModelSelection,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(default)]
    pub archived_at: Option<DateTime<Utc>>,
    pub pull_requests: Vec<PullRequestRef>,
    pub latest_context_usage: Option<TokenUsage>,
    pub total_cost_usd: Option<String>,
    pub forked_from_session_id: Option<NativeSessionId>,
    pub turns: Vec<CanonicalTurn>,
    pub sidecar_artifacts: Vec<CanonicalSidecarArtifact>,
    pub project_settings: Option<CanonicalProjectSettings>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalTurn {
    pub ordinal: u32,
    pub native_turn_key: String,
    pub native_last_assistant_uuid: Option<String>,
    pub user_message_id_key: String,
    pub user_text: String,
    pub user_attachments: Vec<CanonicalAttachment>,
    pub is_compact_summary: bool,
    pub started_at: DateTime<Utc>,
    pub completed_at: DateTime<Utc>,
    pub model_selection: ModelSelection,
    pub token_usage: Option<TokenUsage>,
    pub last_context_usage: Option<TokenUsage>,
    pub items: Vec<CanonicalItem>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachmentKind {
    Image,
    File,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalAttachment {
    pub slot_key: String,
    pub kind: AttachmentKind,
    pub name: String,
    pub mime_type: String,
    pub bytes: Vec<u8>,
    pub sha256: ContentSha256,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemStatus {
    Completed,
    Failed,
    Interrupted,
}

impl ItemStatus {
    pub const fn as_t3_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoStep {
    pub id: String,
    pub text: String,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalSubagent {
    pub native_agent_id: String,
    pub tool_use_id: Option<String>,
    pub title: String,
    pub agent_type: Option<String>,
    pub model: Option<String>,
    pub prompt: String,
    pub result: Option<String>,
    #[serde(default)]
    pub attachments: Vec<CanonicalAttachment>,
    pub status: ItemStatus,
    pub started_at: DateTime<Utc>,
    pub completed_at: DateTime<Utc>,
    pub child_session: Option<Box<CanonicalSession>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CanonicalItem {
    Reasoning {
        native_key: String,
        text: String,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
    AssistantMessage {
        native_key: String,
        text: String,
        attachments: Vec<CanonicalAttachment>,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
    SteeringUserMessage {
        native_key: String,
        text: String,
        #[serde(default)]
        attachments: Vec<CanonicalAttachment>,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
    CommandExecution {
        native_key: String,
        command: String,
        description: Option<String>,
        output: Option<String>,
        #[serde(default)]
        attachments: Vec<CanonicalAttachment>,
        status: ItemStatus,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
    FileChange {
        native_key: String,
        file_name: String,
        operation: String,
        diff_str: String,
        status: ItemStatus,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
    WebSearch {
        native_key: String,
        tool_name: String,
        input: serde_json::Value,
        output: Option<serde_json::Value>,
        #[serde(default)]
        attachments: Vec<CanonicalAttachment>,
        status: ItemStatus,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
    DynamicTool {
        native_key: String,
        tool_name: String,
        input: serde_json::Value,
        output: Option<serde_json::Value>,
        attachments: Vec<CanonicalAttachment>,
        status: ItemStatus,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
    TodoList {
        native_key: String,
        steps: Vec<TodoStep>,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
    ProposedPlan {
        native_key: String,
        markdown: String,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
    UserInputRequest {
        native_key: String,
        questions: serde_json::Value,
        answer: Option<serde_json::Value>,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
    Subagent(CanonicalSubagent),
    Compaction {
        native_key: String,
        before_tokens: Option<u64>,
        after_tokens: Option<u64>,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
    Error {
        native_key: String,
        title: String,
        message: String,
        code: String,
        class: String,
        retryable: bool,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
    SystemNotice {
        native_key: String,
        title: String,
        message: String,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SidecarKind {
    Scratchpad,
    Plan,
    ToolResult,
    FileHistory,
    Workflow,
    MemoryLink,
    SettingsSnapshot,
}

impl SidecarKind {
    pub const fn subdir(self) -> &'static str {
        match self {
            Self::Scratchpad => "scratchpad",
            Self::Plan => "plans",
            Self::ToolResult => "tool-results",
            Self::FileHistory => "file-history",
            Self::Workflow => "workflows",
            Self::MemoryLink => "memory",
            Self::SettingsSnapshot => "settings",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalSidecarArtifact {
    pub kind: SidecarKind,
    pub relative_name: String,
    pub source_path: PathBuf,
    pub copy_into_bundle: bool,
    pub size_bytes: u64,
    pub sha256: Option<ContentSha256>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_content: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpEnvEntry {
    pub name: String,
    pub value: String,
    pub sensitive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum McpTransport {
    Stdio {
        command: String,
        args: Vec<String>,
        env: Vec<McpEnvEntry>,
    },
    Http {
        url: String,
        headers: Vec<McpEnvEntry>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalMcpServer {
    pub enabled: bool,
    pub transport: Option<McpTransport>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CanonicalProjectSettings {
    pub default_model_selection: Option<ModelSelection>,
    pub default_runtime_mode: Option<RuntimeMode>,
    pub mcp_servers: BTreeMap<String, CanonicalMcpServer>,
    pub source_files: Vec<PathBuf>,
}
