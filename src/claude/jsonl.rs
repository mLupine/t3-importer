use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use chrono::{DateTime, Utc};
use serde_json::{Value, json};
use similar::TextDiff;

use crate::claude::artifacts::{
    collect_project_settings, collect_sidecar_artifacts, load_subagent_records,
};
use crate::claude::path_guard::{
    canonicalize_clean, deterministic_file_mtime, expected_owner_uid, has_no_symlink_chain,
    has_parent_dir_component, is_regular_non_symlink_file, matches_expected_uid,
    resolve_contained_regular_file_anchored,
};
use crate::claude::{ClaudeSourceConfig, read_custom_title_sidecar, truncate_title};

#[derive(Debug, thiserror::Error)]
#[error("transcript {0} contains no importable conversation turns")]
pub struct NoImportableTurnsError(pub PathBuf);
use crate::id::{infer_extension, sha256_bytes};
use crate::model::{
    AttachmentKind, CanonicalAttachment, CanonicalItem, CanonicalSession, CanonicalSubagent,
    CanonicalTurn, EntrypointKind, InteractionMode, ItemStatus, ModelOption, ModelSelection,
    NativeSessionId, PullRequestRef, RuntimeMode, SourceKind, TodoStep, TokenUsage,
};

const MAX_INLINE_SPILLOVER_BYTES: usize = 256 * 1024;
const DEFAULT_CLAUDE_MODEL: &str = "claude-sonnet-5-6";
const DEFAULT_CLAUDE_MAX_CONTEXT: u64 = 200_000;

#[derive(Debug)]
struct RawRecord {
    line_no: usize,
    raw: Value,
    rec_type: String,
    subtype: Option<String>,
    uuid: Option<String>,
    parent_uuid: Option<String>,
    logical_parent_uuid: Option<String>,
    message_id: Option<String>,
    is_sidechain: bool,
    timestamp: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone)]
struct ToolResultInfo {
    content_text: Option<String>,
    content_json: Option<Value>,
    attachments: Vec<CanonicalAttachment>,
    is_error: bool,
    timestamp: Option<DateTime<Utc>>,
    raw_tool_use_result: Option<Value>,
}

pub fn parse_claude_session(
    cfg: &ClaudeSourceConfig,
    transcript_path: &Path,
    native_session_id: &NativeSessionId,
    is_subagent_child: bool,
) -> Result<CanonicalSession> {
    if !is_regular_non_symlink_file(transcript_path) {
        bail!(
            "transcript {} is missing or is a symlink",
            transcript_path.display()
        );
    }
    let expected_uid = expected_owner_uid(transcript_path);
    let transcript_mtime = deterministic_file_mtime(transcript_path);
    let file = File::open(transcript_path)
        .with_context(|| format!("opening transcript {}", transcript_path.display()))?;
    let mut reader = BufReader::new(file);

    let mut records: Vec<RawRecord> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut raw_buf: Vec<u8> = Vec::with_capacity(4096);
    let mut line_no = 0usize;

    loop {
        raw_buf.clear();
        let bytes_read = reader.read_until(b'\n', &mut raw_buf).with_context(|| {
            format!(
                "reading transcript {} at line {}",
                transcript_path.display(),
                line_no + 1
            )
        })?;
        if bytes_read == 0 {
            break;
        }
        line_no += 1;
        let line: Cow<'_, str> = match std::str::from_utf8(&raw_buf) {
            Ok(s) => Cow::Borrowed(s),
            Err(err) => {
                warnings.push(format!(
                    "line {line_no}: invalid UTF-8 ({err}); decoded lossily so subsequent history is preserved"
                ));
                String::from_utf8_lossy(&raw_buf)
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let raw: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                warnings.push(format!("line {line_no}: skipped malformed JSON: {err}"));
                continue;
            }
        };
        let rec_type = raw
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let subtype = raw
            .get("subtype")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let uuid = raw
            .get("uuid")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let parent_uuid = raw
            .get("parentUuid")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let logical_parent_uuid = raw
            .get("logicalParentUuid")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let message_id = raw
            .get("message")
            .and_then(|m| m.get("id"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let is_sidechain = raw
            .get("isSidechain")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let timestamp = raw
            .get("timestamp")
            .and_then(Value::as_str)
            .and_then(parse_rfc3339);

        records.push(RawRecord {
            line_no,
            raw,
            rec_type,
            subtype,
            uuid,
            parent_uuid,
            logical_parent_uuid,
            message_id,
            is_sidechain,
            timestamp,
        });
    }

    // Note: `Path::new("ok.jsonl").parent()` returns `Some("")`, not `None`, so normalize empty
    // parent paths to `"."` when `--file ok.jsonl` is invoked from the transcript's own directory.
    let transcript_parent = transcript_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let sidecar_dir = transcript_parent.join(native_session_id.as_str());
    // Reject session if its `<sid>` sidecar directory (or `<sid>/tool-results`, `<sid>/subagents`,
    // `<sid>/workflows`) is a symlink! (Prevents archive-extracted symlinked sidecar root escapes.)
    if fs::symlink_metadata(&sidecar_dir).is_ok()
        && !has_no_symlink_chain(transcript_parent, &sidecar_dir)
    {
        bail!(
            "refusing session {}: sidecar directory {} (or parent) is a symlink",
            native_session_id,
            sidecar_dir.display()
        );
    }
    for sub in ["tool-results", "subagents", "workflows"] {
        let sub_path = sidecar_dir.join(sub);
        if fs::symlink_metadata(&sub_path).is_ok()
            && !has_no_symlink_chain(transcript_parent, &sub_path)
        {
            bail!(
                "refusing session {}: sidecar subdirectory {} is a symlink",
                native_session_id,
                sub_path.display()
            );
        }
    }

    use std::fs;
    // Extract session-wide metadata from all records.
    let mut cwd: Option<PathBuf> = None;
    let mut git_branch: Option<String> = None;
    let mut entrypoint = EntrypointKind::Unknown;
    let mut explicit_title = read_custom_title_sidecar(&sidecar_dir);
    let mut ai_title: Option<String> = None;
    let mut last_prompt_leaf_uuid: Option<String> = None;
    let mut permission_mode: Option<String> = None;
    let mut session_mode: Option<String> = None;
    let mut pull_requests: Vec<PullRequestRef> = Vec::new();
    let mut seen_pr_urls: HashSet<String> = HashSet::new();
    let mut total_cost_usd: Option<String> = None;
    let mut forked_from_session_id: Option<NativeSessionId> = None;
    let mut latest_model: Option<String> = None;
    let mut latest_effort: Option<String> = None;
    let mut first_ts: Option<DateTime<Utc>> = None;
    let mut last_ts: Option<DateTime<Utc>> = None;
    let mut referenced_paths: BTreeSet<PathBuf> = BTreeSet::new();

    for rec in &records {
        if let Some(ts) = rec.timestamp {
            first_ts = Some(first_ts.map_or(ts, |cur| cur.min(ts)));
            last_ts = Some(last_ts.map_or(ts, |cur| cur.max(ts)));
        }
        if cwd.is_none()
            && let Some(c) = rec.raw.get("cwd").and_then(Value::as_str)
            && !c.trim().is_empty()
        {
            cwd = Some(PathBuf::from(c));
        }
        if let Some(b) = rec.raw.get("gitBranch").and_then(Value::as_str)
            && !b.trim().is_empty()
        {
            git_branch = Some(b.to_string());
        }
        if matches!(entrypoint, EntrypointKind::Unknown)
            && let Some(ep) = rec.raw.get("entrypoint").and_then(Value::as_str)
        {
            entrypoint = EntrypointKind::parse(Some(ep));
        }
        if let Some(pm) = rec.raw.get("permissionMode").and_then(Value::as_str) {
            permission_mode = Some(pm.to_string());
        }
        if forked_from_session_id.is_none()
            && let Some(fid) = rec
                .raw
                .get("forkedFrom")
                .and_then(|f| f.get("sessionId"))
                .and_then(Value::as_str)
        {
            forked_from_session_id = NativeSessionId::new(fid).ok();
        }

        match rec.rec_type.as_str() {
            "custom-title" => {
                if let Some(t) = rec.raw.get("customTitle").and_then(Value::as_str) {
                    let t = t.trim();
                    if !t.is_empty() {
                        explicit_title = Some(t.to_string());
                    }
                }
            }
            "ai-title" => {
                if let Some(t) = rec
                    .raw
                    .get("aiTitle")
                    .or_else(|| rec.raw.get("title"))
                    .and_then(Value::as_str)
                {
                    let t = t.trim();
                    if !t.is_empty() {
                        ai_title = Some(t.to_string());
                    }
                }
            }
            "last-prompt" => {
                if let Some(leaf) = rec.raw.get("leafUuid").and_then(Value::as_str) {
                    last_prompt_leaf_uuid = Some(leaf.to_string());
                }
            }
            "mode" => {
                if let Some(m) = rec.raw.get("mode").and_then(Value::as_str) {
                    session_mode = Some(m.to_string());
                }
            }
            "permission-mode" => {
                if let Some(m) = rec
                    .raw
                    .get("permissionMode")
                    .or_else(|| rec.raw.get("mode"))
                    .and_then(Value::as_str)
                {
                    permission_mode = Some(m.to_string());
                }
            }
            "pr-link" => {
                if let (Some(url), Some(num)) = (
                    rec.raw.get("prUrl").and_then(Value::as_str),
                    rec.raw.get("prNumber").and_then(Value::as_u64),
                ) && seen_pr_urls.insert(url.to_string())
                {
                    let repo = rec
                        .raw
                        .get("prRepository")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    pull_requests.push(PullRequestRef {
                        number: num,
                        url: url.to_string(),
                        repository: repo,
                        linked_at: rec.timestamp.unwrap_or(transcript_mtime),
                    });
                }
            }
            "cost-state" => {
                if let Some(cost) = rec.raw.get("totalCostUSD").and_then(Value::as_f64) {
                    total_cost_usd = Some(format!("{cost:.6}"));
                }
            }
            "derived-from" if forked_from_session_id.is_none() => {
                if let Some(arr) = rec.raw.get("sessions").and_then(Value::as_array) {
                    for s in arr {
                        if let Some(id) = s.get("id").and_then(Value::as_str) {
                            forked_from_session_id = NativeSessionId::new(id).ok();
                            break;
                        }
                    }
                }
            }
            "assistant" => {
                if let Some(m) = rec
                    .raw
                    .get("message")
                    .and_then(|m| m.get("model"))
                    .and_then(Value::as_str)
                    .filter(|m| is_real_model_name(m))
                {
                    latest_model = Some(m.to_string());
                }
                if let Some(eff) = rec
                    .raw
                    .get("perTurnEffort")
                    .or_else(|| rec.raw.get("effort"))
                    .and_then(Value::as_str)
                {
                    latest_effort = Some(eff.to_string());
                }
            }
            _ => {}
        }

        if matches!(rec.rec_type.as_str(), "user" | "assistant" | "attachment") {
            collect_referenced_paths(&rec.raw, &mut referenced_paths);
        }
    }

    // Resolve active DAG chain (including sibling records sharing a message.id for parallel tool calls,
    // queued_command attachments, system boundaries, and broken-parent recovery).
    let active_indices = resolve_active_chain(
        &records,
        last_prompt_leaf_uuid.as_deref(),
        is_subagent_child,
        &mut warnings,
    );

    // Index tool_result and advisor_tool_result across ALL eligible records (not just the single linear chain),
    // because parallel tool results hang off sibling assistant records in Claude Code's DAG!
    let allowed_tool_results_dir = sidecar_dir.join("tool-results");
    let mut tool_results_by_id: HashMap<String, ToolResultInfo> = HashMap::new();
    for rec in &records {
        if !is_subagent_child && rec.is_sidechain {
            continue;
        }
        if rec.rec_type == "user" {
            extract_tool_results_from_user_record(
                rec,
                transcript_parent,
                &allowed_tool_results_dir,
                expected_uid,
                &mut tool_results_by_id,
            );
        } else if rec.rec_type == "assistant" {
            extract_advisor_results_from_assistant_record(rec, &mut tool_results_by_id);
        }
    }

    // Load subagents recursively (only for top-level sessions to avoid infinite recursion).
    let subagents_map = if !is_subagent_child {
        load_subagent_records(cfg, &sidecar_dir, &mut warnings)
    } else {
        HashMap::new()
    };
    let mut matched_subagents: HashSet<String> = HashSet::new();

    let default_model = latest_model
        .clone()
        .unwrap_or_else(|| DEFAULT_CLAUDE_MODEL.to_string());
    let default_selection = make_model_selection(&default_model, latest_effort.as_deref());

    let mut turns: Vec<CanonicalTurn> = Vec::new();
    let mut current_turn: Option<CanonicalTurn> = None;
    let mut latest_context_usage: Option<TokenUsage> = None;
    let mut turn_counter: u32 = 0;
    let mut seen_usage_msg_ids: HashSet<String> = HashSet::new();

    let fallback_now = first_ts.unwrap_or(transcript_mtime);

    for &idx in &active_indices {
        let rec = &records[idx];
        let ts = rec.timestamp.unwrap_or(fallback_now);

        match rec.rec_type.as_str() {
            "user" => {
                let is_meta = rec
                    .raw
                    .get("isMeta")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let is_compact = rec
                    .raw
                    .get("isCompactSummary")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let is_tool_result_only = is_pure_tool_result_user_record(&rec.raw);

                if is_tool_result_only {
                    continue;
                }
                if is_meta && !is_compact {
                    continue;
                }

                let (text, attachments) = extract_user_content(rec);
                if text.trim().is_empty() && attachments.is_empty() {
                    continue;
                }

                if let Some(prev) = current_turn.take() {
                    turns.push(prev);
                }
                turn_counter += 1;
                seen_usage_msg_ids.clear();
                let key = rec
                    .uuid
                    .clone()
                    .unwrap_or_else(|| format!("line-{}", rec.line_no));

                current_turn = Some(CanonicalTurn {
                    ordinal: turn_counter,
                    native_turn_key: key.clone(),
                    native_last_assistant_uuid: None,
                    user_message_id_key: key,
                    user_text: text,
                    user_attachments: attachments,
                    is_compact_summary: is_compact,
                    started_at: ts,
                    completed_at: ts,
                    model_selection: default_selection.clone(),
                    token_usage: None,
                    last_context_usage: None,
                    items: Vec::new(),
                });
            }
            "assistant" => {
                let turn =
                    ensure_turn(&mut current_turn, &mut turn_counter, ts, &default_selection);
                turn.completed_at = turn.completed_at.max(ts);
                if let Some(u) = &rec.uuid {
                    turn.native_last_assistant_uuid = Some(u.clone());
                }

                let msg_model = rec
                    .raw
                    .get("message")
                    .and_then(|m| m.get("model"))
                    .and_then(Value::as_str)
                    .filter(|m| is_real_model_name(m));
                let msg_effort = rec
                    .raw
                    .get("perTurnEffort")
                    .or_else(|| rec.raw.get("effort"))
                    .and_then(Value::as_str);
                if let Some(m) = msg_model {
                    turn.model_selection =
                        make_model_selection(m, msg_effort.or(latest_effort.as_deref()));
                }

                // Claude emits one record per content block sharing the same `message.id` and repeating usage.
                // Deduplicate cumulative turn billing by `message.id` (or `requestId`), and track the single-call
                // context window snapshot separately in `last_context_usage`.
                if let Some(usage) = extract_token_usage(&rec.raw, msg_model) {
                    latest_context_usage = Some(usage.clone());
                    turn.last_context_usage = Some(usage.clone());
                    let usage_key = rec
                        .message_id
                        .clone()
                        .or_else(|| {
                            rec.raw
                                .get("requestId")
                                .and_then(Value::as_str)
                                .map(ToOwned::to_owned)
                        })
                        .or_else(|| rec.uuid.clone())
                        .unwrap_or_else(|| format!("line-{}", rec.line_no));
                    if seen_usage_msg_ids.insert(usage_key) {
                        merge_turn_usage(&mut turn.token_usage, usage);
                    }
                }

                if rec
                    .raw
                    .get("isApiErrorMessage")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    let err_msg = extract_assistant_plain_text(&rec.raw)
                        .unwrap_or_else(|| "Claude API error".to_string());
                    let key = rec
                        .uuid
                        .clone()
                        .unwrap_or_else(|| format!("err-line-{}", rec.line_no));
                    turn.items.push(CanonicalItem::Error {
                        native_key: key,
                        title: "API error".to_string(),
                        message: err_msg,
                        code: rec
                            .raw
                            .get("apiErrorType")
                            .and_then(Value::as_str)
                            .unwrap_or("api_error")
                            .to_string(),
                        class: "provider_error".to_string(),
                        retryable: false,
                        started_at: ts,
                        completed_at: ts,
                    });
                    continue;
                }

                // Key every block on the record's unique `uuid` (falling back to `line-{n}`), NEVER shared `message.id`!
                let rec_key = rec
                    .uuid
                    .clone()
                    .unwrap_or_else(|| format!("asst-line-{}", rec.line_no));

                if let Some(blocks) = rec
                    .raw
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(Value::as_array)
                {
                    for (b_idx, block) in blocks.iter().enumerate() {
                        let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                        let block_key = format!("{rec_key}:{btype}:{b_idx}");
                        match btype {
                            "thinking" => {
                                let text = block
                                    .get("thinking")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .trim();
                                if !text.is_empty() {
                                    turn.items.push(CanonicalItem::Reasoning {
                                        native_key: block_key,
                                        text: text.to_string(),
                                        started_at: ts,
                                        completed_at: ts,
                                    });
                                }
                            }
                            "redacted_thinking" => {
                                turn.items.push(CanonicalItem::Reasoning {
                                    native_key: block_key,
                                    text: "[Redacted thinking]".to_string(),
                                    started_at: ts,
                                    completed_at: ts,
                                });
                            }
                            "text" => {
                                let text = block.get("text").and_then(Value::as_str).unwrap_or("");
                                if !text.trim().is_empty() {
                                    turn.items.push(CanonicalItem::AssistantMessage {
                                        native_key: block_key,
                                        text: text.to_string(),
                                        attachments: Vec::new(),
                                        started_at: ts,
                                        completed_at: ts,
                                    });
                                }
                            }
                            "tool_use" | "server_tool_use" => {
                                let tool_id = block
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .unwrap_or(&block_key)
                                    .to_string();
                                let tool_name = block
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("tool")
                                    .to_string();
                                let input =
                                    block.get("input").cloned().unwrap_or_else(|| json!({}));
                                let result = tool_results_by_id.get(&tool_id);
                                let completed_at =
                                    result.and_then(|r| r.timestamp).unwrap_or(ts).max(ts);
                                turn.completed_at = turn.completed_at.max(completed_at);

                                let item = map_claude_tool_to_item(
                                    &tool_id,
                                    &tool_name,
                                    input,
                                    result,
                                    ts,
                                    completed_at,
                                    &subagents_map,
                                    &mut matched_subagents,
                                );
                                turn.items.push(item);
                            }
                            _ => {}
                        }
                    }
                }
            }
            "attachment" => {
                if let Some(att) = rec.raw.get("attachment")
                    && att.get("type").and_then(Value::as_str) == Some("queued_command")
                    && let Some(prompt_text) = extract_queued_prompt_text(att)
                {
                    let trimmed = prompt_text.trim();
                    if !trimmed.is_empty() {
                        let turn = ensure_turn(
                            &mut current_turn,
                            &mut turn_counter,
                            ts,
                            &default_selection,
                        );
                        turn.completed_at = turn.completed_at.max(ts);
                        let key = rec
                            .uuid
                            .clone()
                            .unwrap_or_else(|| format!("queued-line-{}", rec.line_no));
                        let title = if trimmed.starts_with("<task-notification>") {
                            "Task notification"
                        } else {
                            "Queued user prompt"
                        };
                        turn.items.push(CanonicalItem::SystemNotice {
                            native_key: key,
                            title: title.to_string(),
                            message: trimmed.to_string(),
                            started_at: ts,
                            completed_at: ts,
                        });
                    }
                }
            }
            "system" => {
                let sub = rec.subtype.as_deref().unwrap_or("");
                let key = rec
                    .uuid
                    .clone()
                    .unwrap_or_else(|| format!("sys-line-{}", rec.line_no));
                match sub {
                    "compact_boundary" => {
                        let turn = ensure_turn(
                            &mut current_turn,
                            &mut turn_counter,
                            ts,
                            &default_selection,
                        );
                        let meta = rec.raw.get("compactMetadata");
                        let before = meta
                            .and_then(|m| m.get("preTokens"))
                            .and_then(Value::as_u64);
                        let after = meta
                            .and_then(|m| m.get("postTokens"))
                            .and_then(Value::as_u64);
                        turn.items.push(CanonicalItem::Compaction {
                            native_key: key,
                            before_tokens: before,
                            after_tokens: after,
                            started_at: ts,
                            completed_at: ts,
                        });
                    }
                    "api_error" => {
                        let turn = ensure_turn(
                            &mut current_turn,
                            &mut turn_counter,
                            ts,
                            &default_selection,
                        );
                        let err_msg = rec
                            .raw
                            .get("error")
                            .and_then(|e| {
                                e.as_str()
                                    .map(ToOwned::to_owned)
                                    .or_else(|| Some(e.to_string()))
                            })
                            .unwrap_or_else(|| "Claude API retry error".to_string());
                        turn.items.push(CanonicalItem::Error {
                            native_key: key,
                            title: "Provider retry".to_string(),
                            message: err_msg,
                            code: "api_error".to_string(),
                            class: "transport_error".to_string(),
                            retryable: true,
                            started_at: ts,
                            completed_at: ts,
                        });
                    }
                    "informational" | "local_command" => {
                        if let Some(content) = rec.raw.get("content").and_then(Value::as_str) {
                            let clean = content.trim();
                            if !clean.is_empty() {
                                let turn = ensure_turn(
                                    &mut current_turn,
                                    &mut turn_counter,
                                    ts,
                                    &default_selection,
                                );
                                turn.items.push(CanonicalItem::SystemNotice {
                                    native_key: key,
                                    title: if sub == "local_command" {
                                        "Local command".to_string()
                                    } else {
                                        "Notice".to_string()
                                    },
                                    message: clean.to_string(),
                                    started_at: ts,
                                    completed_at: ts,
                                });
                            }
                        }
                    }
                    "model_refusal_no_fallback" | "model_refusal_fallback" => {
                        let turn = ensure_turn(
                            &mut current_turn,
                            &mut turn_counter,
                            ts,
                            &default_selection,
                        );
                        let category = rec
                            .raw
                            .get("apiRefusalCategory")
                            .and_then(Value::as_str)
                            .unwrap_or("refusal");
                        turn.items.push(CanonicalItem::Error {
                            native_key: key,
                            title: format!("Model refusal ({category})"),
                            message: rec
                                .raw
                                .get("apiRefusalExplanation")
                                .and_then(Value::as_str)
                                .unwrap_or("Model declined the request")
                                .to_string(),
                            code: sub.to_string(),
                            class: "provider_error".to_string(),
                            retryable: sub == "model_refusal_fallback",
                            started_at: ts,
                            completed_at: ts,
                        });
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    if let Some(last) = current_turn.take() {
        turns.push(last);
    }

    // Attach any unmatched subagent transcripts onto the final turn so zero subagent transcripts are lost.
    if !is_subagent_child && !subagents_map.is_empty() {
        let mut unmatched: Vec<&CanonicalSubagent> = subagents_map
            .values()
            .filter(|sa| !matched_subagents.contains(&sa.native_agent_id))
            .collect();
        unmatched.sort_by(|a, b| {
            a.started_at
                .cmp(&b.started_at)
                .then_with(|| a.native_agent_id.cmp(&b.native_agent_id))
        });
        if !unmatched.is_empty() {
            let fallback_ts = last_ts.unwrap_or(fallback_now);
            if turns.is_empty() {
                turn_counter += 1;
                turns.push(CanonicalTurn {
                    ordinal: turn_counter,
                    native_turn_key: "subagents-only".to_string(),
                    native_last_assistant_uuid: None,
                    user_message_id_key: "subagents-only".to_string(),
                    user_text: "(Imported session with subagent transcripts)".to_string(),
                    user_attachments: Vec::new(),
                    is_compact_summary: false,
                    started_at: fallback_ts,
                    completed_at: fallback_ts,
                    model_selection: default_selection.clone(),
                    token_usage: None,
                    last_context_usage: None,
                    items: Vec::new(),
                });
            }
            let last_turn = turns.last_mut().expect("non-empty");
            for sa in unmatched {
                last_turn.items.push(CanonicalItem::Subagent(sa.clone()));
            }
        }
    }

    if turns.is_empty() {
        return Err(NoImportableTurnsError(transcript_path.to_path_buf()).into());
    }

    let raw_cwd = cwd.unwrap_or_else(|| transcript_parent.to_path_buf());
    let (project_root, worktree_path) = resolve_project_and_worktree(&raw_cwd);
    let project_title = project_root
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| project_root.display().to_string());

    let (title, has_explicit_title) = if let Some(t) = explicit_title {
        (t, true)
    } else if let Some(t) = ai_title {
        (t, false)
    } else if let Some(first_prompt) = turns
        .iter()
        .find(|t| !t.is_compact_summary && !t.user_text.trim().is_empty())
        .map(|t| truncate_title(&t.user_text, 72))
    {
        (first_prompt, false)
    } else {
        let short_id: String = native_session_id.as_str().chars().take(8).collect();
        (format!("Imported Claude session {short_id}"), false)
    };

    let created_at = first_ts
        .or_else(|| turns.first().map(|t| t.started_at))
        .unwrap_or(transcript_mtime);
    let updated_at = last_ts
        .or_else(|| turns.last().map(|t| t.completed_at))
        .unwrap_or(created_at);

    // Safe default: unknown, missing, or `dontAsk` (auto-deny prompts) maps to `approval-required`.
    let runtime_mode = match permission_mode.as_deref() {
        Some("bypassPermissions") => RuntimeMode::FullAccess,
        Some("acceptEdits") => RuntimeMode::AutoAcceptEdits,
        _ => RuntimeMode::ApprovalRequired,
    };
    let interaction_mode = match session_mode.as_deref() {
        Some("plan") => InteractionMode::Plan,
        _ => InteractionMode::Default,
    };

    let (sidecar_artifacts, project_settings) = if is_subagent_child {
        (Vec::new(), None)
    } else {
        let artifacts = collect_sidecar_artifacts(
            cfg,
            native_session_id,
            &sidecar_dir,
            Some(transcript_parent),
            &project_root,
            expected_uid,
            &referenced_paths,
        );
        let settings = collect_project_settings(cfg, &project_root, &raw_cwd);
        (artifacts, settings)
    };

    Ok(CanonicalSession {
        source: SourceKind::ClaudeCode,
        native_session_id: native_session_id.clone(),
        transcript_path: transcript_path.to_path_buf(),
        project_root,
        project_title,
        worktree_path,
        git_branch,
        title,
        has_explicit_title,
        entrypoint,
        is_external_mirror: false,
        runtime_mode,
        interaction_mode,
        model_selection: default_selection,
        created_at,
        updated_at,
        archived_at: None,
        pull_requests,
        latest_context_usage,
        total_cost_usd,
        forked_from_session_id,
        turns,
        sidecar_artifacts,
        project_settings,
        warnings,
    })
}

fn is_real_model_name(m: &str) -> bool {
    let t = m.trim();
    !t.is_empty() && !(t.starts_with('<') && t.ends_with('>'))
}

fn extract_queued_prompt_text(att: &Value) -> Option<String> {
    let val = att.get("prompt").or_else(|| att.get("content"))?;
    match val {
        Value::String(s) => Some(s.clone()),
        Value::Array(blocks) => {
            let parts: Vec<&str> = blocks
                .iter()
                .filter_map(|b| {
                    b.as_str().or_else(|| {
                        if b.get("type").and_then(Value::as_str) == Some("text") {
                            b.get("text").and_then(Value::as_str)
                        } else {
                            None
                        }
                    })
                })
                .collect();
            if parts.is_empty() {
                None
            } else {
                Some(parts.join("\n"))
            }
        }
        _ => None,
    }
}

fn resolve_active_chain(
    records: &[RawRecord],
    preferred_leaf: Option<&str>,
    include_sidechain: bool,
    warnings: &mut Vec<String>,
) -> Vec<usize> {
    let mut uuid_to_idx: HashMap<&str, usize> = HashMap::new();
    let mut assistant_by_msg_id: HashMap<&str, Vec<usize>> = HashMap::new();

    for (idx, rec) in records.iter().enumerate() {
        if !include_sidechain && rec.is_sidechain {
            continue;
        }
        if let Some(u) = rec.uuid.as_deref() {
            uuid_to_idx.insert(u, idx);
        }
        if rec.rec_type == "assistant"
            && let Some(mid) = rec.message_id.as_deref()
        {
            assistant_by_msg_id.entry(mid).or_default().push(idx);
        }
    }

    let last_conv_idx = records.iter().enumerate().rev().find_map(|(idx, r)| {
        if !include_sidechain && r.is_sidechain {
            return None;
        }
        if matches!(r.rec_type.as_str(), "user" | "assistant") && r.uuid.is_some() {
            Some(idx)
        } else {
            None
        }
    });

    let tip_idx = match (
        preferred_leaf.and_then(|u| uuid_to_idx.get(u).copied()),
        last_conv_idx,
    ) {
        (Some(leaf_idx), Some(last_idx)) if leaf_idx >= last_idx => Some(leaf_idx),
        (_, Some(last_idx)) => Some(last_idx),
        (Some(leaf_idx), None) => Some(leaf_idx),
        (None, None) => None,
    };

    let Some(mut cur_idx) = tip_idx else {
        return (0..records.len())
            .filter(|&i| include_sidechain || !records[i].is_sidechain)
            .collect();
    };

    let mut chain = Vec::new();
    let mut visited = HashSet::new();
    while visited.insert(cur_idx) {
        chain.push(cur_idx);
        let rec = &records[cur_idx];
        let next_parent = rec
            .parent_uuid
            .as_deref()
            .or(rec.logical_parent_uuid.as_deref());
        match next_parent {
            Some(parent_id) => {
                if let Some(&parent_idx) = uuid_to_idx.get(parent_id) {
                    cur_idx = parent_idx;
                } else {
                    // Missing parentUuid in transcript: bridge to the nearest earlier eligible record
                    // in file order so prior history is never silently dropped.
                    warnings.push(format!(
                        "line {}: missing parentUuid `{parent_id}`; bridged to nearest earlier record",
                        rec.line_no
                    ));
                    let fallback = (0..cur_idx).rev().find(|&i| {
                        let r = &records[i];
                        (include_sidechain || !r.is_sidechain)
                            && matches!(r.rec_type.as_str(), "user" | "assistant" | "system")
                            && r.uuid.is_some()
                    });
                    match fallback {
                        Some(fb_idx) => cur_idx = fb_idx,
                        None => break,
                    }
                }
            }
            None => break,
        }
    }
    chain.reverse();

    // Expand active chain with:
    // 1. Sibling assistant records sharing `message.id` (parallel tool calls emitted on sibling DAG branches).
    // 2. Relevant system records & `attachment/queued_command` records whose parent is on the active chain.
    let mut active_set: HashSet<usize> = chain.iter().copied().collect();
    let mut expanded_chain = Vec::with_capacity(chain.len() + 16);
    let mut seen_msg_ids: HashSet<&str> = HashSet::new();

    for idx in chain {
        expanded_chain.push(idx);
        let rec = &records[idx];
        if rec.rec_type == "assistant"
            && let Some(mid) = rec.message_id.as_deref()
            && seen_msg_ids.insert(mid)
            && let Some(siblings) = assistant_by_msg_id.get(mid)
        {
            for &sib_idx in siblings {
                if active_set.insert(sib_idx) {
                    expanded_chain.push(sib_idx);
                }
            }
        }
    }

    let mut extras_by_pos: HashMap<usize, Vec<usize>> = HashMap::new();
    for (idx, rec) in records.iter().enumerate() {
        if active_set.contains(&idx) || (!include_sidechain && rec.is_sidechain) {
            continue;
        }
        let keep_system = rec.rec_type == "system"
            && matches!(
                rec.subtype.as_deref(),
                Some(
                    "compact_boundary"
                        | "api_error"
                        | "informational"
                        | "local_command"
                        | "model_refusal_no_fallback"
                        | "model_refusal_fallback"
                )
            );
        let keep_queued = rec.rec_type == "attachment"
            && rec
                .raw
                .get("attachment")
                .and_then(|a| a.get("type"))
                .and_then(Value::as_str)
                == Some("queued_command");

        if (keep_system || keep_queued)
            && let Some(p_idx) = rec
                .parent_uuid
                .as_deref()
                .or(rec.logical_parent_uuid.as_deref())
                .and_then(|p| uuid_to_idx.get(p).copied())
            && active_set.contains(&p_idx)
        {
            extras_by_pos.entry(p_idx).or_default().push(idx);
        }
    }

    let mut merged = Vec::with_capacity(expanded_chain.len() + 8);
    for idx in expanded_chain {
        merged.push(idx);
        if let Some(extras) = extras_by_pos.remove(&idx) {
            merged.extend(extras);
        }
    }
    merged
}

fn is_pure_tool_result_user_record(raw: &Value) -> bool {
    let Some(content) = raw.get("message").and_then(|m| m.get("content")) else {
        return false;
    };
    let Some(arr) = content.as_array() else {
        return false;
    };
    !arr.is_empty()
        && arr
            .iter()
            .all(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
}

fn extract_user_content(rec: &RawRecord) -> (String, Vec<CanonicalAttachment>) {
    let Some(content) = rec.raw.get("message").and_then(|m| m.get("content")) else {
        return (String::new(), Vec::new());
    };
    let key_prefix = rec
        .uuid
        .as_deref()
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("line-{}", rec.line_no));

    match content {
        Value::String(s) => (s.clone(), Vec::new()),
        Value::Array(blocks) => {
            let mut texts = Vec::new();
            let mut attachments = Vec::new();
            for (idx, b) in blocks.iter().enumerate() {
                match b.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = b.get("text").and_then(Value::as_str) {
                            texts.push(t.to_string());
                        }
                    }
                    Some("image") => {
                        if let Some(att) =
                            decode_image_block(b, &format!("{key_prefix}:img:{idx}"), idx)
                        {
                            attachments.push(att);
                        } else if let Some(url) = extract_media_source_url(b) {
                            texts.push(format!("[Image URL: {url}]"));
                        }
                    }
                    Some("document") => {
                        if let Some(att) =
                            decode_document_block(b, &format!("{key_prefix}:doc:{idx}"), idx)
                        {
                            attachments.push(att);
                        } else if let Some(url) = extract_media_source_url(b) {
                            texts.push(format!("[Document URL: {url}]"));
                        }
                    }
                    _ => {}
                }
            }
            (texts.join("\n"), attachments)
        }
        _ => (String::new(), Vec::new()),
    }
}

fn extract_tool_results_from_user_record(
    rec: &RawRecord,
    transcript_parent: &Path,
    allowed_tool_results_dir: &Path,
    expected_uid: Option<u32>,
    out: &mut HashMap<String, ToolResultInfo>,
) {
    let Some(arr) = rec
        .raw
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_array)
    else {
        return;
    };
    let raw_tool_use_result = rec.raw.get("toolUseResult").cloned();

    for b in arr {
        if b.get("type").and_then(Value::as_str) != Some("tool_result") {
            continue;
        }
        let Some(tool_use_id) = b.get("tool_use_id").and_then(Value::as_str) else {
            continue;
        };
        let is_error = b.get("is_error").and_then(Value::as_bool).unwrap_or(false);
        let mut attachments = Vec::new();
        let (content_text, content_json) = match b.get("content") {
            Some(Value::String(s)) => {
                let hydrated = hydrate_persisted_output(
                    s,
                    transcript_parent,
                    allowed_tool_results_dir,
                    expected_uid,
                );
                (Some(hydrated.clone()), Some(Value::String(hydrated)))
            }
            Some(Value::Array(items)) => {
                let mut text_parts = Vec::new();
                let mut residual_items = Vec::new();
                for (i, item) in items.iter().enumerate() {
                    match item.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if let Some(t) = item.get("text").and_then(Value::as_str) {
                                text_parts.push(hydrate_persisted_output(
                                    t,
                                    transcript_parent,
                                    allowed_tool_results_dir,
                                    expected_uid,
                                ));
                            }
                        }
                        Some("image") => {
                            if let Some(att) =
                                decode_image_block(item, &format!("{tool_use_id}:img:{i}"), i)
                            {
                                attachments.push(att);
                            } else if let Some(url) = extract_media_source_url(item) {
                                text_parts.push(format!("[Image URL: {url}]"));
                            } else {
                                residual_items.push(strip_inline_base64(item));
                            }
                        }
                        Some("document") => {
                            if let Some(att) =
                                decode_document_block(item, &format!("{tool_use_id}:doc:{i}"), i)
                            {
                                attachments.push(att);
                            } else if let Some(url) = extract_media_source_url(item) {
                                text_parts.push(format!("[Document URL: {url}]"));
                            } else {
                                residual_items.push(strip_inline_base64(item));
                            }
                        }
                        _ => {
                            residual_items.push(strip_inline_base64(item));
                        }
                    }
                }
                let joined = if text_parts.is_empty() {
                    None
                } else {
                    Some(text_parts.join("\n"))
                };
                // Never duplicate multi-MB base64 payloads inside `turn_items` once extracted
                // into `attachments`; only keep non-attachment residual JSON blocks (with any
                // raw `source.data` stripped).
                let json_out = match &joined {
                    Some(s) => Some(Value::String(s.clone())),
                    None if !residual_items.is_empty() => Some(Value::Array(residual_items)),
                    None => None,
                };
                (joined, json_out)
            }
            Some(other) => {
                let sanitized = strip_inline_base64(other);
                (Some(sanitized.to_string()), Some(sanitized))
            }
            None => (None, None),
        };

        out.insert(
            tool_use_id.to_string(),
            ToolResultInfo {
                content_text,
                content_json,
                attachments,
                is_error,
                timestamp: rec.timestamp,
                raw_tool_use_result: raw_tool_use_result.clone(),
            },
        );
    }
}

fn extract_advisor_results_from_assistant_record(
    rec: &RawRecord,
    out: &mut HashMap<String, ToolResultInfo>,
) {
    let Some(arr) = rec
        .raw
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_array)
    else {
        return;
    };
    for b in arr {
        if b.get("type").and_then(Value::as_str) != Some("advisor_tool_result") {
            continue;
        }
        let Some(tool_use_id) = b.get("tool_use_id").and_then(Value::as_str) else {
            continue;
        };
        let content = b.get("content").cloned();
        out.insert(
            tool_use_id.to_string(),
            ToolResultInfo {
                content_text: content.as_ref().map(|c| c.to_string()),
                content_json: content,
                attachments: Vec::new(),
                is_error: false,
                timestamp: rec.timestamp,
                raw_tool_use_result: None,
            },
        );
    }
}

fn hydrate_persisted_output(
    raw: &str,
    transcript_parent: &Path,
    allowed_tool_results_dir: &Path,
    expected_uid: Option<u32>,
) -> String {
    if !raw.contains("<persisted-output>") {
        return raw.to_string();
    }
    for line in raw.lines() {
        if let Some(rest) = line.split("Full output saved to:").nth(1) {
            let path_str = rest.trim().trim_end_matches('.');
            let Some(safe_path) = resolve_contained_regular_file_anchored(
                Some(transcript_parent),
                Path::new(path_str),
                allowed_tool_results_dir,
                expected_uid,
            ) else {
                continue;
            };
            let Ok(file) = File::open(&safe_path) else {
                continue;
            };
            let Ok(meta) = file.metadata() else {
                continue;
            };
            if !meta.is_file() || !matches_expected_uid(&meta, expected_uid) {
                continue;
            }
            let total_len = meta.len();
            let cap = (MAX_INLINE_SPILLOVER_BYTES + 1) as u64;
            let mut bytes = Vec::with_capacity(
                (total_len.min(cap) as usize).min(MAX_INLINE_SPILLOVER_BYTES + 1),
            );
            if file.take(cap).read_to_end(&mut bytes).is_ok() {
                let slice = &bytes[..bytes.len().min(MAX_INLINE_SPILLOVER_BYTES)];
                let mut text = String::from_utf8_lossy(slice).to_string();
                if total_len > MAX_INLINE_SPILLOVER_BYTES as u64
                    || bytes.len() > MAX_INLINE_SPILLOVER_BYTES
                {
                    let omitted = total_len.saturating_sub(MAX_INLINE_SPILLOVER_BYTES as u64);
                    text.push_str(&format!(
                        "\n... [truncated {omitted} bytes; full file preserved in imported tool-results]"
                    ));
                }
                return text;
            }
        }
    }
    raw.to_string()
}

fn extract_media_source_url(block: &Value) -> Option<&str> {
    let source = block.get("source")?;
    if source.get("type").and_then(Value::as_str) == Some("url") {
        source
            .get("url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    } else {
        None
    }
}

fn strip_inline_base64(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            let is_base64_source = map.get("type").and_then(Value::as_str) == Some("base64");
            for (k, v) in map {
                if is_base64_source && k == "data" {
                    out.insert(k.clone(), Value::String("[omitted-base64]".to_string()));
                } else {
                    out.insert(k.clone(), strip_inline_base64(v));
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(strip_inline_base64).collect()),
        _ => val.clone(),
    }
}

fn decode_image_block(block: &Value, slot_key: &str, idx: usize) -> Option<CanonicalAttachment> {
    let source = block.get("source")?;
    if source.get("type").and_then(Value::as_str) != Some("base64") {
        return None;
    }
    let mime = source
        .get("media_type")
        .and_then(Value::as_str)
        .unwrap_or("image/png")
        .to_string();
    let data = source.get("data").and_then(Value::as_str)?;
    let bytes = BASE64.decode(data.trim()).ok()?;
    let ext = infer_extension(AttachmentKind::Image, &mime, "");
    let sha256 = sha256_bytes(&bytes);
    Some(CanonicalAttachment {
        slot_key: slot_key.to_string(),
        kind: AttachmentKind::Image,
        name: format!("image-{}.{}", idx + 1, ext),
        mime_type: mime,
        bytes,
        sha256,
    })
}

fn decode_document_block(block: &Value, slot_key: &str, idx: usize) -> Option<CanonicalAttachment> {
    let source = block.get("source")?;
    let source_type = source.get("type").and_then(Value::as_str)?;
    let (mime, bytes) = match source_type {
        "base64" => {
            let mime = source
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("application/pdf")
                .to_string();
            let data = source.get("data").and_then(Value::as_str)?;
            let bytes = BASE64.decode(data.trim()).ok()?;
            (mime, bytes)
        }
        "text" => {
            let mime = source
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("text/plain")
                .to_string();
            let data = source.get("data").and_then(Value::as_str)?;
            (mime, data.as_bytes().to_vec())
        }
        "content" => {
            let text = match source.get("content")? {
                Value::String(s) => s.clone(),
                Value::Array(arr) => arr
                    .iter()
                    .filter_map(|item| item.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\n"),
                _ => return None,
            };
            ("text/plain".to_string(), text.into_bytes())
        }
        _ => return None,
    };
    let ext = infer_extension(AttachmentKind::File, &mime, "");
    let name = block
        .get("title")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("document-{}.{}", idx + 1, ext));
    let sha256 = sha256_bytes(&bytes);
    Some(CanonicalAttachment {
        slot_key: slot_key.to_string(),
        kind: AttachmentKind::File,
        name,
        mime_type: mime,
        bytes,
        sha256,
    })
}

#[allow(clippy::too_many_arguments)]
fn map_claude_tool_to_item(
    tool_id: &str,
    tool_name: &str,
    input: Value,
    result: Option<&ToolResultInfo>,
    started_at: DateTime<Utc>,
    completed_at: DateTime<Utc>,
    subagents_map: &HashMap<String, CanonicalSubagent>,
    matched_subagents: &mut HashSet<String>,
) -> CanonicalItem {
    let normalized = tool_name.to_ascii_lowercase().replace([' ', '_', '-'], "");
    // Missing tool_result must NEVER be misreported as `Completed`.
    let status = match result {
        Some(r) if r.is_error => ItemStatus::Failed,
        Some(_) => ItemStatus::Completed,
        None => ItemStatus::Interrupted,
    };

    match normalized.as_str() {
        "bash" | "powershell" => {
            let cmd = input
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let desc = input
                .get("description")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            CanonicalItem::CommandExecution {
                native_key: tool_id.to_string(),
                command: cmd,
                description: desc,
                output: result.and_then(|r| r.content_text.clone()),
                attachments: result.map(|r| r.attachments.clone()).unwrap_or_default(),
                status,
                started_at,
                completed_at,
            }
        }
        "edit" | "multiedit" | "write" | "notebookedit" => {
            let (file_name, operation, diff_str) = build_file_change(&normalized, &input);
            CanonicalItem::FileChange {
                native_key: tool_id.to_string(),
                file_name,
                operation,
                diff_str,
                status,
                started_at,
                completed_at,
            }
        }
        "websearch" | "webfetch" => CanonicalItem::WebSearch {
            native_key: tool_id.to_string(),
            tool_name: tool_name.to_string(),
            input,
            output: result.and_then(|r| r.content_json.clone()),
            attachments: result.map(|r| r.attachments.clone()).unwrap_or_default(),
            status,
            started_at,
            completed_at,
        },
        "todowrite" => {
            let steps = extract_todo_steps(&input);
            CanonicalItem::TodoList {
                native_key: tool_id.to_string(),
                steps,
                started_at,
                completed_at,
            }
        }
        "exitplanmode" => {
            let markdown = input
                .get("plan")
                .and_then(Value::as_str)
                .or_else(|| result.and_then(|r| r.content_text.as_deref()))
                .unwrap_or("")
                .to_string();
            CanonicalItem::ProposedPlan {
                native_key: tool_id.to_string(),
                markdown,
                started_at,
                completed_at,
            }
        }
        "askuserquestion" => {
            let questions = input.get("questions").cloned().unwrap_or_else(|| json!([]));
            let answer = result.and_then(|r| {
                r.raw_tool_use_result
                    .clone()
                    .or_else(|| r.content_json.clone())
            });
            CanonicalItem::UserInputRequest {
                native_key: tool_id.to_string(),
                questions,
                answer,
                started_at,
                completed_at,
            }
        }
        "agent" | "task" => {
            if let Some(sa) = subagents_map
                .values()
                .find(|s| s.tool_use_id.as_deref() == Some(tool_id))
            {
                matched_subagents.insert(sa.native_agent_id.clone());
                let mut cloned = sa.clone();
                if cloned.prompt.is_empty()
                    && let Some(p) = input.get("prompt").and_then(Value::as_str)
                {
                    cloned.prompt = p.to_string();
                }
                if cloned.result.is_none() {
                    cloned.result = result.and_then(|r| r.content_text.clone());
                }
                if cloned.attachments.is_empty()
                    && let Some(r) = result
                {
                    cloned.attachments = r.attachments.clone();
                }
                CanonicalItem::Subagent(cloned)
            } else {
                let title = input
                    .get("description")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| "Subagent".to_string());
                let prompt = input
                    .get("prompt")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let agent_type = input
                    .get("subagent_type")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let model = input
                    .get("model")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                CanonicalItem::Subagent(CanonicalSubagent {
                    native_agent_id: tool_id.to_string(),
                    tool_use_id: Some(tool_id.to_string()),
                    title,
                    agent_type,
                    model,
                    prompt,
                    result: result.and_then(|r| r.content_text.clone()),
                    attachments: result.map(|r| r.attachments.clone()).unwrap_or_default(),
                    status,
                    started_at,
                    completed_at,
                    child_session: None,
                })
            }
        }
        _ => CanonicalItem::DynamicTool {
            native_key: tool_id.to_string(),
            tool_name: tool_name.to_string(),
            input,
            output: result.and_then(|r| r.content_json.clone()),
            attachments: result.map(|r| r.attachments.clone()).unwrap_or_default(),
            status,
            started_at,
            completed_at,
        },
    }
}

fn build_file_change(normalized_tool: &str, input: &Value) -> (String, String, String) {
    let file_name = input
        .get("file_path")
        .or_else(|| input.get("notebook_path"))
        .or_else(|| input.get("path"))
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();

    match normalized_tool {
        "write" => {
            let content = input.get("content").and_then(Value::as_str).unwrap_or("");
            let diff = TextDiff::from_lines("", content)
                .unified_diff()
                .header("/dev/null", &file_name)
                .to_string();
            (file_name, "create".to_string(), diff)
        }
        "edit" => {
            let old = input
                .get("old_string")
                .and_then(Value::as_str)
                .unwrap_or("");
            let new = input
                .get("new_string")
                .and_then(Value::as_str)
                .unwrap_or("");
            let diff = TextDiff::from_lines(old, new)
                .unified_diff()
                .header(&file_name, &file_name)
                .to_string();
            (file_name, "edit".to_string(), diff)
        }
        "multiedit" => {
            let mut combined = String::new();
            if let Some(edits) = input.get("edits").and_then(Value::as_array) {
                for e in edits {
                    let old = e.get("old_string").and_then(Value::as_str).unwrap_or("");
                    let new = e.get("new_string").and_then(Value::as_str).unwrap_or("");
                    combined.push_str(
                        &TextDiff::from_lines(old, new)
                            .unified_diff()
                            .header(&file_name, &file_name)
                            .to_string(),
                    );
                }
            }
            (file_name, "edit".to_string(), combined)
        }
        _ => {
            let new_source = input
                .get("new_source")
                .and_then(Value::as_str)
                .unwrap_or("");
            let diff = TextDiff::from_lines("", new_source)
                .unified_diff()
                .header(&file_name, &file_name)
                .to_string();
            (file_name, "edit".to_string(), diff)
        }
    }
}

fn extract_todo_steps(input: &Value) -> Vec<TodoStep> {
    let Some(todos) = input.get("todos").and_then(Value::as_array) else {
        return Vec::new();
    };
    todos
        .iter()
        .enumerate()
        .filter_map(|(idx, item)| {
            let text = item
                .get("content")
                .or_else(|| item.get("text"))
                .and_then(Value::as_str)?
                .trim()
                .to_string();
            if text.is_empty() {
                return None;
            }
            let status = match item.get("status").and_then(Value::as_str) {
                Some("completed") => "completed",
                Some("in_progress") => "in_progress",
                _ => "pending",
            }
            .to_string();
            let id = item
                .get("id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("step-{}", idx + 1));
            Some(TodoStep { id, text, status })
        })
        .collect()
}

fn extract_token_usage(raw: &Value, model: Option<&str>) -> Option<TokenUsage> {
    let usage = raw.get("message")?.get("usage")?;
    let input_tokens = usage
        .get("input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output_tokens = usage
        .get("output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached_input_tokens = usage
        .get("cache_read_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_creation_tokens = usage
        .get("cache_creation_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning_tokens = usage
        .get("output_tokens_details")
        .and_then(|d| d.get("thinking_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if input_tokens == 0
        && output_tokens == 0
        && cached_input_tokens == 0
        && cache_creation_tokens == 0
    {
        return None;
    }
    let models = model.map(|m| vec![m.to_string()]).unwrap_or_default();
    Some(TokenUsage {
        input_tokens,
        output_tokens,
        cached_input_tokens,
        cache_creation_tokens,
        reasoning_tokens,
        max_context_tokens: infer_max_context(model),
        models,
    })
}

fn infer_max_context(model: Option<&str>) -> u64 {
    match model {
        Some(m) if m.contains("opus-5") || m.contains("sonnet-5") || m.contains("1m") => 1_000_000,
        _ => DEFAULT_CLAUDE_MAX_CONTEXT,
    }
}

fn merge_turn_usage(slot: &mut Option<TokenUsage>, next: TokenUsage) {
    match slot {
        None => *slot = Some(next),
        Some(cur) => {
            cur.input_tokens = cur.input_tokens.saturating_add(next.input_tokens);
            cur.output_tokens = cur.output_tokens.saturating_add(next.output_tokens);
            cur.cached_input_tokens = cur
                .cached_input_tokens
                .saturating_add(next.cached_input_tokens);
            cur.cache_creation_tokens = cur
                .cache_creation_tokens
                .saturating_add(next.cache_creation_tokens);
            cur.reasoning_tokens = cur.reasoning_tokens.saturating_add(next.reasoning_tokens);
            cur.max_context_tokens = cur.max_context_tokens.max(next.max_context_tokens);
            for m in next.models {
                if !cur.models.contains(&m) {
                    cur.models.push(m);
                }
            }
        }
    }
}

fn make_model_selection(model: &str, effort: Option<&str>) -> ModelSelection {
    let mut options = Vec::new();
    if let Some(eff) = effort {
        let trimmed = eff.trim();
        if !trimmed.is_empty() {
            options.push(ModelOption {
                id: "effort".to_string(),
                value: Value::String(trimmed.to_string()),
            });
        }
    }
    ModelSelection {
        instance_id: SourceKind::ClaudeCode.t3_driver().to_string(),
        model: model.to_string(),
        options,
    }
}

fn ensure_turn<'a>(
    current_turn: &'a mut Option<CanonicalTurn>,
    turn_counter: &mut u32,
    ts: DateTime<Utc>,
    default_selection: &ModelSelection,
) -> &'a mut CanonicalTurn {
    if current_turn.is_none() {
        *turn_counter += 1;
        *current_turn = Some(CanonicalTurn {
            ordinal: *turn_counter,
            native_turn_key: format!("synthetic-turn-{}", *turn_counter),
            native_last_assistant_uuid: None,
            user_message_id_key: format!("synthetic-user-{}", *turn_counter),
            user_text: String::new(),
            user_attachments: Vec::new(),
            is_compact_summary: false,
            started_at: ts,
            completed_at: ts,
            model_selection: default_selection.clone(),
            token_usage: None,
            last_context_usage: None,
            items: Vec::new(),
        });
    }
    current_turn.as_mut().expect("just initialized")
}

fn extract_assistant_plain_text(raw: &Value) -> Option<String> {
    let arr = raw.get("message")?.get("content")?.as_array()?;
    let mut out = Vec::new();
    for b in arr {
        if b.get("type").and_then(Value::as_str) == Some("text")
            && let Some(t) = b.get("text").and_then(Value::as_str)
        {
            out.push(t);
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out.join("\n"))
    }
}

fn parse_rfc3339(s: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(s)
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

pub(crate) fn resolve_project_and_worktree(cwd: &Path) -> (PathBuf, Option<PathBuf>) {
    let canonical = canonicalize_clean(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let dot_git = canonical.join(".git");
    if dot_git.is_file()
        && let Ok(content) = std::fs::read_to_string(&dot_git)
        && let Some(gitdir_str) = content.trim().strip_prefix("gitdir:")
    {
        let gitdir = PathBuf::from(gitdir_str.trim());
        let resolved_gitdir = if gitdir.is_absolute() {
            gitdir
        } else {
            canonical.join(gitdir)
        };
        if let Some(parent) = resolved_gitdir.parent()
            && parent.file_name().and_then(|n| n.to_str()) == Some("worktrees")
            && let Some(common_git_dir) = parent.parent()
            && let Some(main_root) = common_git_dir.parent()
        {
            let main_canonical =
                canonicalize_clean(main_root).unwrap_or_else(|_| main_root.to_path_buf());
            if main_canonical != canonical {
                return (main_canonical, Some(canonical));
            }
        }
    }
    (canonical, None)
}

fn collect_referenced_paths(v: &Value, out: &mut BTreeSet<PathBuf>) {
    match v {
        Value::String(s) => {
            for token in s.split(|c: char| {
                c.is_whitespace()
                    || matches!(
                        c,
                        '"' | '\'' | '(' | ')' | '[' | ']' | '<' | '>' | ',' | ';'
                    )
            }) {
                let norm = token.trim_end_matches('.').replace('\\', "/");
                if norm.starts_with("/tmp/claude")
                    || norm.starts_with("/private/tmp/claude")
                    || norm.contains("/.claude/plans/")
                    || norm.contains("/scratchpad/")
                {
                    let p = PathBuf::from(token.trim_end_matches('.'));
                    if p.is_absolute() && !has_parent_dir_component(&p) {
                        out.insert(p);
                    }
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_referenced_paths(item, out);
            }
        }
        Value::Object(map) => {
            for val in map.values() {
                collect_referenced_paths(val, out);
            }
        }
        _ => {}
    }
}
