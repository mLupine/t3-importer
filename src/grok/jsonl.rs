use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result};
use base64::Engine as _;
use chrono::{DateTime, TimeZone, Utc};
use serde_json::{Value, json};
use similar::TextDiff;

use crate::claude::path_guard::{
    expected_owner_uid, has_no_symlink_chain, is_regular_non_symlink_file,
    resolve_contained_regular_file_anchored,
};
use crate::grok::artifacts::{
    check_owner_uid, grok_max_context_tokens, normalize_grok_model_selection, read_bounded_bytes,
};
use crate::id::sha256_bytes;
use crate::model::{
    AttachmentKind, CanonicalAttachment, CanonicalItem, CanonicalSubagent, CanonicalTurn,
    InteractionMode, ItemStatus, ModelSelection, TodoStep, TokenUsage,
};

const MAX_TERMINAL_LOG_BYTES: u64 = 256 * 1024;
const MAX_INLINE_IMAGE_BYTES: usize = 25 * 1024 * 1024;
const MAX_PLAN_MD_BYTES: u64 = 1024 * 1024;

#[derive(Debug)]
pub struct ParsedGrokUpdates {
    pub turns: Vec<CanonicalTurn>,
    pub interaction_mode: InteractionMode,
    pub latest_model: Option<String>,
    pub is_t3_originated: bool,
    pub subagent_refs: Vec<GrokSubagentEventRef>,
    pub first_timestamp: Option<DateTime<Utc>>,
    pub last_timestamp: Option<DateTime<Utc>>,
    pub latest_context_usage: Option<TokenUsage>,
    pub total_cost_usd_ticks: u64,
    pub tool_call_count: usize,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct GrokSubagentEventRef {
    pub child_session_id: String,
    pub turn_index: usize,
    pub item_index: usize,
    pub tool_call_id: Option<String>,
    pub subagent_type: Option<String>,
    pub description: Option<String>,
    pub prompt: Option<String>,
    pub output: Option<String>,
    pub status: ItemStatus,
    pub started_at: DateTime<Utc>,
    pub completed_at: DateTime<Utc>,
}

#[derive(Debug, Clone)]
struct DraftTurn {
    prompt_index: u64,
    native_turn_key: String,
    prompt_id: Option<String>,
    user_message_id_key: String,
    user_text: String,
    user_attachments: Vec<CanonicalAttachment>,
    is_compact_summary: bool,
    started_at: DateTime<Utc>,
    completed_at: DateTime<Utc>,
    model_selection: ModelSelection,
    token_usage: Option<TokenUsage>,
    last_context_usage: Option<TokenUsage>,
    last_snapshot_tokens: Option<u64>,
    items: Vec<DraftItem>,
    has_non_user_output: bool,
    error_count: usize,
    last_todo_signature: Option<String>,
}

#[derive(Debug, Clone)]
enum DraftItem {
    Ready(CanonicalItem),
    Tool(ToolCallDraft),
    Subagent(SubagentDraft),
}

#[derive(Debug, Clone)]
struct ToolCallDraft {
    tool_call_id: String,
    tool_name: String,
    acp_kind: String,
    namespace: Option<String>,
    title: String,
    raw_input: Value,
    locations: Vec<String>,
    text_outputs: Vec<String>,
    diffs: Vec<DiffPatch>,
    attachments: Vec<CanonicalAttachment>,
    raw_output: Option<Value>,
    status: Option<ItemStatus>,
    cancelled: bool,
    started_at: DateTime<Utc>,
    completed_at: DateTime<Utc>,
    linked_subagent_id: Option<String>,
    emitted_todo_steps: Option<Vec<TodoStep>>,
    background_task_id: Option<String>,
    background_completed: bool,
}

#[derive(Debug, Clone)]
struct DiffPatch {
    path: String,
    old_text: String,
    new_text: String,
}

#[derive(Debug, Clone)]
struct SubagentDraft {
    child_session_id: String,
    tool_call_id: Option<String>,
    title: String,
    agent_type: Option<String>,
    prompt: String,
    result: Option<String>,
    status: ItemStatus,
    started_at: DateTime<Utc>,
    completed_at: DateTime<Utc>,
}

/// Fast heuristic for `--file` auto-detection: returns `true` when `path` looks like a
/// Grok Build ACP `updates.jsonl` transcript.
pub fn looks_like_grok_transcript(path: &Path) -> bool {
    if !is_regular_non_symlink_file(path) {
        return false;
    }
    let Ok(file) = File::open(path) else {
        return false;
    };
    let mut reader = BufReader::new(file);
    let mut raw_buf = Vec::new();
    for _ in 0..25 {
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
        let method = v.get("method").and_then(Value::as_str).unwrap_or("");
        if method == "_x.ai/session/update" {
            return true;
        }
        if method == "session/update"
            && v.pointer("/params/update/sessionUpdate")
                .and_then(Value::as_str)
                .is_some()
            && (v.get("timestamp_us").is_some()
                || v.get("timestamp").and_then(Value::as_i64).is_some())
        {
            return true;
        }
    }
    false
}

/// Extracts the native Grok Build session ID from a standalone `updates.jsonl` file.
pub fn probe_grok_file_session_key(path: &Path) -> Option<String> {
    if !is_regular_non_symlink_file(path) {
        return None;
    }
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut raw_buf = Vec::new();
    for _ in 0..30 {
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
        if let Some(sid) = v
            .pointer("/params/sessionId")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(sid.to_string());
        }
    }
    None
}

/// Parses a Grok Build `updates.jsonl` stream into canonical turns, items, usage, and
/// subagent references.
pub fn parse_grok_updates(
    updates_path: &Path,
    session_dir: Option<&Path>,
    default_model: &ModelSelection,
    default_reasoning_effort: Option<&str>,
    fallback_ts: DateTime<Utc>,
    declared_context_window: Option<u64>,
) -> Result<ParsedGrokUpdates> {
    let file = File::open(updates_path)
        .with_context(|| format!("failed to open {}", updates_path.display()))?;
    let mut reader = BufReader::new(file);
    let max_context_tokens = grok_max_context_tokens(declared_context_window);

    let mut turns: Vec<DraftTurn> = Vec::new();
    let mut tool_index: HashMap<String, (usize, usize)> = HashMap::new();
    let mut task_to_tool_call: HashMap<String, String> = HashMap::new();
    let mut subagent_index: HashMap<String, (usize, usize)> = HashMap::new();
    let mut pending_prompt_id: Option<String> = None;
    let mut rewind_epoch: u32 = 0;
    let mut interaction_mode = InteractionMode::Default;
    let mut latest_model: Option<String> = None;
    let mut is_t3_originated = false;
    let mut first_timestamp: Option<DateTime<Utc>> = None;
    let mut last_timestamp: Option<DateTime<Utc>> = None;
    let mut latest_context_usage: Option<TokenUsage> = None;
    let mut total_cost_usd_ticks: u64 = 0;
    let mut warnings: Vec<String> = Vec::new();
    let mut emitted_plan_md = false;

    let mut raw_buf: Vec<u8> = Vec::new();
    let mut line_idx: usize = 0;
    loop {
        raw_buf.clear();
        match reader.read_until(b'\n', &mut raw_buf) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) => {
                warnings.push(format!(
                    "I/O error reading {} line {}: {err}",
                    updates_path.display(),
                    line_idx + 1
                ));
                break;
            }
        }
        let cur_line_idx = line_idx;
        line_idx += 1;

        let line = match std::str::from_utf8(&raw_buf) {
            Ok(s) => s,
            Err(err) => {
                warnings.push(format!(
                    "skipping invalid UTF-8 line {} in {}: {err}",
                    cur_line_idx + 1,
                    updates_path.display()
                ));
                continue;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(obj) = serde_json::from_str::<Value>(trimmed) else {
            warnings.push(format!(
                "skipping malformed JSONL line {} in {}",
                cur_line_idx + 1,
                updates_path.display()
            ));
            continue;
        };
        let line_idx = cur_line_idx;

        let ts = extract_event_timestamp(&obj).unwrap_or(fallback_ts);
        if first_timestamp.is_none() {
            first_timestamp = Some(ts);
        }
        last_timestamp = Some(ts);

        // Single-call context window snapshot from `params._meta.totalTokens` (distinct from
        // cumulative turn billing usage in `turn_completed.usage`).
        let snapshot_total_tokens = obj
            .pointer("/params/_meta/totalTokens")
            .and_then(Value::as_u64)
            .filter(|&t| t > 0);
        if let (Some(tok), Some(turn)) = (snapshot_total_tokens, turns.last_mut()) {
            turn.last_snapshot_tokens = Some(tok);
        }

        let Some(upd) = obj.pointer("/params/update") else {
            continue;
        };
        let Some(kind) = upd.get("sessionUpdate").and_then(Value::as_str) else {
            continue;
        };
        let event_id = obj
            .pointer("/params/_meta/eventId")
            .and_then(Value::as_str)
            .map(ToString::to_string);

        match kind {
            "current_mode_update" => {
                if let Some(mode) = upd.get("currentModeId").and_then(Value::as_str) {
                    if mode.eq_ignore_ascii_case("plan") {
                        interaction_mode = InteractionMode::Plan;
                    } else {
                        interaction_mode = InteractionMode::Default;
                    }
                }
            }
            "hook_execution" => {
                if let Some(pid) = upd
                    .get("prompt_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    if pid.starts_with("t3-") {
                        is_t3_originated = true;
                    }
                    if upd.get("event_name").and_then(Value::as_str) == Some("user_prompt_submit") {
                        pending_prompt_id = Some(pid.to_string());
                    }
                }
            }
            "rewind_marker" => {
                let target_idx = upd
                    .get("target_prompt_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                rewind_epoch = rewind_epoch.saturating_add(1);
                turns.retain(|t| t.prompt_index < target_idx);
                rebuild_indices(
                    &turns,
                    &mut tool_index,
                    &mut task_to_tool_call,
                    &mut subagent_index,
                );
                pending_prompt_id = None;
            }
            "user_message_chunk" => {
                let meta = upd.get("_meta");
                let is_interjection = meta
                    .and_then(|m| m.get("interjection"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let is_synthetic = meta
                    .and_then(|m| m.get("syntheticPrompt"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                    || meta
                        .and_then(|m| m.get("hideFromScrollback"))
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                let chunk_model = meta
                    .and_then(|m| m.get("modelId"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if let Some(m) = chunk_model {
                    latest_model = Some(m.to_string());
                }
                let prompt_index_opt = meta
                    .and_then(|m| m.get("promptIndex"))
                    .and_then(Value::as_u64);

                let (raw_text, attachments) = extract_content_text_and_attachments(
                    upd.get("content"),
                    &format!("user-line-{}", line_idx + 1),
                    &mut warnings,
                );

                if is_interjection {
                    let cleaned = unwrap_interjection_text(&raw_text);
                    if cleaned.trim().is_empty() && attachments.is_empty() {
                        continue;
                    }
                    if let Some(turn) = turns.last_mut() {
                        let key = event_id
                            .clone()
                            .unwrap_or_else(|| format!("steer:line:{}", line_idx + 1));
                        turn.items
                            .push(DraftItem::Ready(CanonicalItem::SteeringUserMessage {
                                native_key: key,
                                text: cleaned,
                                attachments,
                                started_at: ts,
                                completed_at: ts,
                            }));
                        turn.has_non_user_output = true;
                        turn.completed_at = turn.completed_at.max(ts);
                    } else {
                        let turn_model = chunk_model
                            .map(|m| {
                                normalize_grok_model_selection(Some(m), default_reasoning_effort)
                            })
                            .unwrap_or_else(|| default_model.clone());
                        let next_idx = prompt_index_opt.unwrap_or(0);
                        let key_suffix = event_id
                            .clone()
                            .unwrap_or_else(|| format!("line:{}", line_idx + 1));
                        turns.push(DraftTurn {
                            prompt_index: next_idx,
                            native_turn_key: format!("grok-turn:{rewind_epoch}:{key_suffix}"),
                            prompt_id: pending_prompt_id.take(),
                            user_message_id_key: format!("user:{rewind_epoch}:{key_suffix}"),
                            user_text: cleaned,
                            user_attachments: attachments,
                            is_compact_summary: false,
                            started_at: ts,
                            completed_at: ts,
                            model_selection: turn_model,
                            token_usage: None,
                            last_context_usage: None,
                            last_snapshot_tokens: snapshot_total_tokens,
                            items: Vec::new(),
                            has_non_user_output: false,
                            error_count: 0,
                            last_todo_signature: None,
                        });
                    }
                    continue;
                }

                let cleaned_text = if is_synthetic {
                    strip_system_reminder_tags(&raw_text)
                } else {
                    raw_text
                };

                // Coalesce consecutive user_message_chunk events belonging to the same prompt
                // before any assistant/tool output has started on the current turn.
                let can_coalesce = turns.last().is_some_and(|t| {
                    !t.has_non_user_output
                        && prompt_index_opt
                            .map(|pi| pi == t.prompt_index)
                            .unwrap_or(true)
                });
                if can_coalesce {
                    if let Some(turn) = turns.last_mut() {
                        turn.user_text.push_str(&cleaned_text);
                        turn.user_attachments.extend(attachments);
                        turn.completed_at = turn.completed_at.max(ts);
                    }
                } else {
                    let next_prompt_index = prompt_index_opt.unwrap_or_else(|| {
                        turns
                            .last()
                            .map(|t| t.prompt_index.saturating_add(1))
                            .unwrap_or(0)
                    });
                    let turn_model = chunk_model
                        .map(|m| normalize_grok_model_selection(Some(m), default_reasoning_effort))
                        .unwrap_or_else(|| default_model.clone());
                    let key_suffix = event_id
                        .clone()
                        .unwrap_or_else(|| format!("line:{}", line_idx + 1));
                    let pid = pending_prompt_id.take();
                    let native_turn_key = match &pid {
                        Some(p) => format!("grok-turn:{rewind_epoch}:{p}"),
                        None => format!("grok-turn:{rewind_epoch}:{key_suffix}"),
                    };
                    turns.push(DraftTurn {
                        prompt_index: next_prompt_index,
                        native_turn_key,
                        prompt_id: pid,
                        user_message_id_key: format!("user:{rewind_epoch}:{key_suffix}"),
                        user_text: cleaned_text,
                        user_attachments: attachments,
                        is_compact_summary: is_synthetic,
                        started_at: ts,
                        completed_at: ts,
                        model_selection: turn_model,
                        token_usage: None,
                        last_context_usage: None,
                        last_snapshot_tokens: snapshot_total_tokens,
                        items: Vec::new(),
                        has_non_user_output: false,
                        error_count: 0,
                        last_todo_signature: None,
                    });
                }
            }
            "agent_thought_chunk" => {
                let (text, _att) = extract_content_text_and_attachments(
                    upd.get("content"),
                    &format!("thought-line-{}", line_idx + 1),
                    &mut warnings,
                );
                if text.is_empty() {
                    continue;
                }
                let turn = ensure_active_turn(
                    &mut turns,
                    rewind_epoch,
                    default_model,
                    ts,
                    line_idx,
                    event_id.as_deref(),
                );
                turn.has_non_user_output = true;
                turn.completed_at = turn.completed_at.max(ts);
                if let Some(DraftItem::Ready(CanonicalItem::Reasoning {
                    text: existing,
                    completed_at,
                    ..
                })) = turn.items.last_mut()
                {
                    existing.push_str(&text);
                    *completed_at = (*completed_at).max(ts);
                } else {
                    let key = event_id
                        .clone()
                        .unwrap_or_else(|| format!("thought:line:{}", line_idx + 1));
                    turn.items.push(DraftItem::Ready(CanonicalItem::Reasoning {
                        native_key: key,
                        text,
                        started_at: ts,
                        completed_at: ts,
                    }));
                }
            }
            "agent_message_chunk" => {
                let (text, attachments) = extract_content_text_and_attachments(
                    upd.get("content"),
                    &format!("msg-line-{}", line_idx + 1),
                    &mut warnings,
                );
                if text.is_empty() && attachments.is_empty() {
                    continue;
                }
                let turn = ensure_active_turn(
                    &mut turns,
                    rewind_epoch,
                    default_model,
                    ts,
                    line_idx,
                    event_id.as_deref(),
                );
                turn.has_non_user_output = true;
                turn.completed_at = turn.completed_at.max(ts);
                if let Some(DraftItem::Ready(CanonicalItem::AssistantMessage {
                    text: existing,
                    attachments: existing_att,
                    completed_at,
                    ..
                })) = turn.items.last_mut()
                {
                    existing.push_str(&text);
                    existing_att.extend(attachments);
                    *completed_at = (*completed_at).max(ts);
                } else {
                    let key = event_id
                        .clone()
                        .unwrap_or_else(|| format!("msg:line:{}", line_idx + 1));
                    turn.items
                        .push(DraftItem::Ready(CanonicalItem::AssistantMessage {
                            native_key: key,
                            text,
                            attachments,
                            started_at: ts,
                            completed_at: ts,
                        }));
                }
            }
            "tool_call" => {
                let Some(tool_call_id) = upd
                    .get("toolCallId")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                else {
                    continue;
                };
                let turn_idx = ensure_active_turn_idx(
                    &mut turns,
                    rewind_epoch,
                    default_model,
                    ts,
                    line_idx,
                    event_id.as_deref(),
                );
                let meta_tool = upd.pointer("/_meta/x.ai~1tool");
                let tool_name = meta_tool
                    .and_then(|m| m.get("name"))
                    .and_then(Value::as_str)
                    .or_else(|| upd.get("title").and_then(Value::as_str))
                    .or_else(|| upd.get("kind").and_then(Value::as_str))
                    .unwrap_or("tool")
                    .to_string();
                let acp_kind = upd
                    .get("kind")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let namespace = meta_tool
                    .and_then(|m| m.get("namespace"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let title = upd
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or(&tool_name)
                    .to_string();
                let raw_input = upd.get("rawInput").cloned().unwrap_or(Value::Null);
                let locations = extract_locations(upd.get("locations"));
                let init_status = parse_tool_status(upd);
                let cancelled = is_tool_cancelled(upd);

                let mut draft = ToolCallDraft {
                    tool_call_id: tool_call_id.clone(),
                    tool_name,
                    acp_kind,
                    namespace,
                    title,
                    raw_input,
                    locations,
                    text_outputs: Vec::new(),
                    diffs: Vec::new(),
                    attachments: Vec::new(),
                    raw_output: None,
                    status: init_status,
                    cancelled,
                    started_at: ts,
                    completed_at: ts,
                    linked_subagent_id: None,
                    emitted_todo_steps: None,
                    background_task_id: None,
                    background_completed: false,
                };
                if let Some(steps) = extract_todos_from_value(&draft.raw_input) {
                    draft.emitted_todo_steps = Some(steps);
                }

                // Merge only if the existing tool call is in the SAME turn; a reused `toolCallId`
                // in a later turn gets its own item and updates `tool_index` for future updates.
                if let Some(&(existing_t, existing_i)) = tool_index.get(&tool_call_id)
                    && existing_t == turn_idx
                {
                    if let Some(DraftItem::Tool(existing)) = turns
                        .get_mut(existing_t)
                        .and_then(|t| t.items.get_mut(existing_i))
                    {
                        merge_tool_call_update(existing, upd, ts, &mut warnings);
                    }
                } else {
                    let turn = &mut turns[turn_idx];
                    turn.has_non_user_output = true;
                    turn.completed_at = turn.completed_at.max(ts);
                    if let Some(ref steps) = draft.emitted_todo_steps {
                        turn.last_todo_signature = Some(todo_signature(steps));
                    }
                    let item_idx = turn.items.len();
                    turn.items.push(DraftItem::Tool(draft));
                    tool_index.insert(tool_call_id, (turn_idx, item_idx));
                }
            }
            "tool_call_update" => {
                let Some(tool_call_id) = upd
                    .get("toolCallId")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                if let Some(&(t_idx, i_idx)) = tool_index.get(tool_call_id) {
                    if let Some(turn) = turns.get_mut(t_idx) {
                        turn.completed_at = turn.completed_at.max(ts);
                        if let Some(DraftItem::Tool(draft)) = turn.items.get_mut(i_idx) {
                            merge_tool_call_update(draft, upd, ts, &mut warnings);
                            if let Some(ref steps) = draft.emitted_todo_steps {
                                turn.last_todo_signature = Some(todo_signature(steps));
                            }
                            if draft.tool_name == "exit_plan_mode"
                                && draft.status == Some(ItemStatus::Completed)
                                && !emitted_plan_md
                                && let Some(sdir) = session_dir
                                && let Some(plan_md) = read_contained_plan_md(sdir)
                            {
                                emitted_plan_md = true;
                                turn.items
                                    .push(DraftItem::Ready(CanonicalItem::ProposedPlan {
                                        native_key: format!("{tool_call_id}:plan"),
                                        markdown: plan_md,
                                        started_at: ts,
                                        completed_at: ts,
                                    }));
                            }
                        }
                    }
                } else {
                    // Orphan tool_call_update without a preceding tool_call: preserve it cleanly!
                    let turn_idx = ensure_active_turn_idx(
                        &mut turns,
                        rewind_epoch,
                        default_model,
                        ts,
                        line_idx,
                        event_id.as_deref(),
                    );
                    let meta_tool = upd.pointer("/_meta/x.ai~1tool");
                    let tool_name = meta_tool
                        .and_then(|m| m.get("name"))
                        .and_then(Value::as_str)
                        .or_else(|| upd.get("title").and_then(Value::as_str))
                        .or_else(|| upd.get("kind").and_then(Value::as_str))
                        .unwrap_or("tool")
                        .to_string();
                    let mut draft = ToolCallDraft {
                        tool_call_id: tool_call_id.to_string(),
                        tool_name: tool_name.clone(),
                        acp_kind: upd
                            .get("kind")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        namespace: meta_tool
                            .and_then(|m| m.get("namespace"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string),
                        title: upd
                            .get("title")
                            .and_then(Value::as_str)
                            .unwrap_or(&tool_name)
                            .to_string(),
                        raw_input: Value::Null,
                        locations: Vec::new(),
                        text_outputs: Vec::new(),
                        diffs: Vec::new(),
                        attachments: Vec::new(),
                        raw_output: None,
                        status: None,
                        cancelled: false,
                        started_at: ts,
                        completed_at: ts,
                        linked_subagent_id: None,
                        emitted_todo_steps: None,
                        background_task_id: None,
                        background_completed: false,
                    };
                    merge_tool_call_update(&mut draft, upd, ts, &mut warnings);
                    let turn = &mut turns[turn_idx];
                    turn.has_non_user_output = true;
                    turn.completed_at = turn.completed_at.max(ts);
                    let item_idx = turn.items.len();
                    turn.items.push(DraftItem::Tool(draft));
                    tool_index.insert(tool_call_id.to_string(), (turn_idx, item_idx));
                }
            }
            "task_backgrounded" => {
                let tc_id = upd
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let task_id = upd
                    .get("task_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if let (Some(tcid), Some(tid)) = (tc_id, task_id) {
                    task_to_tool_call.insert(tid.to_string(), tcid.to_string());
                    if let Some(&(t_idx, i_idx)) = tool_index.get(tcid)
                        && let Some(DraftItem::Tool(draft)) =
                            turns.get_mut(t_idx).and_then(|t| t.items.get_mut(i_idx))
                    {
                        draft.background_task_id = Some(tid.to_string());
                    }
                }
            }
            "task_completed" => {
                if let Some(snap) = upd.get("task_snapshot") {
                    let task_id = snap
                        .get("task_id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    let resolved_tcid = task_id.map(|tid| {
                        task_to_tool_call
                            .get(tid)
                            .map(String::as_str)
                            .unwrap_or(tid)
                    });
                    if let Some(tcid) = resolved_tcid
                        && let Some(&(t_idx, i_idx)) = tool_index.get(tcid)
                        && let Some(DraftItem::Tool(draft)) =
                            turns.get_mut(t_idx).and_then(|t| t.items.get_mut(i_idx))
                    {
                        let explicitly_killed = snap
                            .get("explicitly_killed")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let has_signal = snap.get("signal").is_some_and(|v| !v.is_null());
                        let exit_code = snap.get("exit_code").and_then(Value::as_i64);
                        let status = if explicitly_killed || has_signal {
                            ItemStatus::Interrupted
                        } else if let Some(code) = exit_code {
                            if code == 0 {
                                ItemStatus::Completed
                            } else {
                                ItemStatus::Failed
                            }
                        } else {
                            match snap.get("status").and_then(Value::as_str) {
                                Some("completed") => ItemStatus::Completed,
                                Some("killed" | "cancelled") => ItemStatus::Interrupted,
                                Some("failed" | "error" | "timed_out") => ItemStatus::Failed,
                                _ => ItemStatus::Interrupted,
                            }
                        };
                        draft.status = Some(status);
                        draft.background_completed = true;
                        draft.completed_at = draft.completed_at.max(ts);
                        if let Some(out) = snap
                            .get("output")
                            .or_else(|| snap.get("stdout"))
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            draft.text_outputs.push(out.to_string());
                        }
                    }
                }
            }
            "plan" => {
                let steps = extract_plan_entries(upd.get("entries"));
                if steps.is_empty() {
                    continue;
                }
                let sig = todo_signature(&steps);
                let turn = ensure_active_turn(
                    &mut turns,
                    rewind_epoch,
                    default_model,
                    ts,
                    line_idx,
                    event_id.as_deref(),
                );
                turn.has_non_user_output = true;
                turn.completed_at = turn.completed_at.max(ts);
                // If a recent `todo_write` call in this turn (even with parallel tool calls in
                // between) preceded this authoritative full `plan` update, replace its steps in
                // place instead of emitting a duplicate TodoList card.
                let mut replaced_prev_todo = false;
                for item in turn.items.iter_mut().rev() {
                    match item {
                        DraftItem::Tool(prev_tc) if prev_tc.tool_name == "todo_write" => {
                            prev_tc.emitted_todo_steps = Some(steps.clone());
                            prev_tc.completed_at = prev_tc.completed_at.max(ts);
                            replaced_prev_todo = true;
                            break;
                        }
                        DraftItem::Ready(CanonicalItem::TodoList { .. }) => break,
                        _ => {}
                    }
                }
                if replaced_prev_todo {
                    turn.last_todo_signature = Some(sig);
                    continue;
                }
                if turn.last_todo_signature.as_deref() == Some(sig.as_str()) {
                    continue;
                }
                turn.last_todo_signature = Some(sig);
                let key = event_id
                    .clone()
                    .unwrap_or_else(|| format!("plan:line:{}", line_idx + 1));
                turn.items.push(DraftItem::Ready(CanonicalItem::TodoList {
                    native_key: key,
                    steps,
                    started_at: ts,
                    completed_at: ts,
                }));
            }
            "subagent_spawned" => {
                let Some(child_id) = upd
                    .get("child_session_id")
                    .or_else(|| upd.get("subagent_id"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                else {
                    continue;
                };
                let description = upd
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let subagent_type = upd
                    .get("subagent_type")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let prompt = upd
                    .get("prompt")
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
                    .unwrap_or_default();

                if let Some(&(t_idx, i_idx)) = subagent_index.get(&child_id) {
                    if let Some(DraftItem::Subagent(sa)) =
                        turns.get_mut(t_idx).and_then(|t| t.items.get_mut(i_idx))
                    {
                        if let Some(d) = description {
                            sa.title = d;
                        }
                        if sa.agent_type.is_none() {
                            sa.agent_type = subagent_type;
                        }
                        if sa.prompt.is_empty() && !prompt.is_empty() {
                            sa.prompt = prompt;
                        }
                    }
                    continue;
                }

                // Check if a preceding `spawn_subagent` tool call in the active turn already
                // spawned this child (matching output containing `subagent_id: <child_id>` or
                // matching description). If so, link it instead of duplicating!
                let turn_idx = ensure_active_turn_idx(
                    &mut turns,
                    rewind_epoch,
                    default_model,
                    ts,
                    line_idx,
                    event_id.as_deref(),
                );
                let mut linked_tool_call_id: Option<String> = None;
                let mut inherited_prompt = prompt;
                for item in turns[turn_idx].items.iter_mut().rev() {
                    if let DraftItem::Tool(tc) = item
                        && tc.tool_name == "spawn_subagent"
                        && tc.linked_subagent_id.is_none()
                    {
                        let tc_desc = tc
                            .raw_input
                            .get("description")
                            .and_then(Value::as_str)
                            .map(str::trim);
                        let matches_desc =
                            description.as_deref().is_some() && tc_desc == description.as_deref();
                        let matches_out = tc
                            .text_outputs
                            .iter()
                            .any(|o| o.contains(child_id.as_str()));
                        if matches_out || matches_desc {
                            tc.linked_subagent_id = Some(child_id.clone());
                            linked_tool_call_id = Some(tc.tool_call_id.clone());
                            if inherited_prompt.is_empty()
                                && let Some(p) = tc.raw_input.get("prompt").and_then(Value::as_str)
                            {
                                inherited_prompt = p.to_string();
                            }
                            break;
                        }
                    }
                }

                let title = description
                    .or_else(|| subagent_type.clone())
                    .unwrap_or_else(|| format!("Subagent {child_id}"));
                let turn = &mut turns[turn_idx];
                turn.has_non_user_output = true;
                turn.completed_at = turn.completed_at.max(ts);
                let item_idx = turn.items.len();
                turn.items.push(DraftItem::Subagent(SubagentDraft {
                    child_session_id: child_id.clone(),
                    tool_call_id: linked_tool_call_id,
                    title,
                    agent_type: subagent_type,
                    prompt: inherited_prompt,
                    result: None,
                    status: ItemStatus::Interrupted,
                    started_at: ts,
                    completed_at: ts,
                }));
                subagent_index.insert(child_id, (turn_idx, item_idx));
            }
            "subagent_finished" => {
                let Some(child_id) = upd
                    .get("child_session_id")
                    .or_else(|| upd.get("subagent_id"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let status = match upd.get("status").and_then(Value::as_str) {
                    Some("completed") => ItemStatus::Completed,
                    Some("failed" | "error") => ItemStatus::Failed,
                    Some("cancelled" | "interrupted" | "killed") => ItemStatus::Interrupted,
                    _ => ItemStatus::Interrupted,
                };
                let output = upd
                    .get("output")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);

                if let Some(&(t_idx, i_idx)) = subagent_index.get(child_id) {
                    if let Some(turn) = turns.get_mut(t_idx) {
                        turn.completed_at = turn.completed_at.max(ts);
                        if let Some(DraftItem::Subagent(sa)) = turn.items.get_mut(i_idx) {
                            sa.status = status;
                            sa.completed_at = sa.completed_at.max(ts);
                            if output.is_some() {
                                sa.result = output;
                            }
                        }
                    }
                } else {
                    let turn_idx = ensure_active_turn_idx(
                        &mut turns,
                        rewind_epoch,
                        default_model,
                        ts,
                        line_idx,
                        event_id.as_deref(),
                    );
                    let turn = &mut turns[turn_idx];
                    turn.has_non_user_output = true;
                    turn.completed_at = turn.completed_at.max(ts);
                    let item_idx = turn.items.len();
                    turn.items.push(DraftItem::Subagent(SubagentDraft {
                        child_session_id: child_id.to_string(),
                        tool_call_id: None,
                        title: format!("Subagent {child_id}"),
                        agent_type: None,
                        prompt: String::new(),
                        result: output,
                        status,
                        started_at: ts,
                        completed_at: ts,
                    }));
                    subagent_index.insert(child_id.to_string(), (turn_idx, item_idx));
                }
            }
            "auto_compact_completed" => {
                let turn = ensure_active_turn(
                    &mut turns,
                    rewind_epoch,
                    default_model,
                    ts,
                    line_idx,
                    event_id.as_deref(),
                );
                turn.has_non_user_output = true;
                turn.completed_at = turn.completed_at.max(ts);
                let key = event_id
                    .clone()
                    .unwrap_or_else(|| format!("compact:line:{}", line_idx + 1));
                turn.items.push(DraftItem::Ready(CanonicalItem::Compaction {
                    native_key: key,
                    before_tokens: upd.get("tokens_before").and_then(Value::as_u64),
                    after_tokens: upd.get("tokens_after").and_then(Value::as_u64),
                    started_at: ts,
                    completed_at: ts,
                }));
            }
            "session_recap" => {
                if let Some(summary) = upd
                    .get("summary")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let turn = ensure_active_turn(
                        &mut turns,
                        rewind_epoch,
                        default_model,
                        ts,
                        line_idx,
                        event_id.as_deref(),
                    );
                    turn.has_non_user_output = true;
                    turn.completed_at = turn.completed_at.max(ts);
                    let key = event_id
                        .clone()
                        .unwrap_or_else(|| format!("recap:line:{}", line_idx + 1));
                    turn.items
                        .push(DraftItem::Ready(CanonicalItem::SystemNotice {
                            native_key: key,
                            title: "Session recap".to_string(),
                            message: summary.to_string(),
                            started_at: ts,
                            completed_at: ts,
                        }));
                }
            }
            "turn_completed" => {
                if let Some(pid) = upd.get("prompt_id").and_then(Value::as_str)
                    && pid.starts_with("t3-")
                {
                    is_t3_originated = true;
                }
                if let Some(turn) = turns.last_mut() {
                    turn.has_non_user_output = true;
                    turn.completed_at = turn.completed_at.max(ts);

                    if let Some(usage_val) = upd.get("usage")
                        && let Some((usage, cost_ticks)) = parse_grok_usage(
                            usage_val,
                            max_context_tokens,
                            &turn.model_selection.model,
                        )
                    {
                        total_cost_usd_ticks = total_cost_usd_ticks.saturating_add(cost_ticks);
                        turn.token_usage = Some(usage);
                    }
                    // Single-call context window usage comes strictly from `params._meta.totalTokens`,
                    // never from the cumulative turn billing total in `turn_completed.usage`.
                    if let Some(snap_tokens) = turn.last_snapshot_tokens {
                        let ctx = TokenUsage {
                            input_tokens: snap_tokens,
                            output_tokens: 0,
                            cached_input_tokens: 0,
                            cache_creation_tokens: 0,
                            reasoning_tokens: 0,
                            max_context_tokens,
                            models: vec![turn.model_selection.model.clone()],
                        };
                        turn.last_context_usage = Some(ctx.clone());
                        latest_context_usage = Some(ctx);
                    }

                    let stop_reason = upd.get("stop_reason").and_then(Value::as_str).unwrap_or("");
                    let err_msg = extract_error_string(upd.get("error"));
                    if err_msg.is_some() || matches!(stop_reason, "error" | "rate_limit" | "failed")
                    {
                        let msg = err_msg.unwrap_or_else(|| {
                            format!("Turn ended with stop_reason `{stop_reason}`")
                        });
                        let idx = turn.error_count;
                        turn.error_count += 1;
                        let code = if stop_reason.is_empty() {
                            "turn_error"
                        } else {
                            stop_reason
                        };
                        turn.items.push(DraftItem::Ready(CanonicalItem::Error {
                            native_key: format!("{}:error:{idx}", turn.native_turn_key),
                            title: "Grok Build error".to_string(),
                            message: msg,
                            code: code.to_string(),
                            class: if stop_reason == "rate_limit" {
                                "rate_limit".to_string()
                            } else {
                                "runtime".to_string()
                            },
                            retryable: stop_reason == "rate_limit",
                            started_at: ts,
                            completed_at: ts,
                        }));
                    }
                }
            }
            _ => {}
        }
    }

    // Also link any `spawn_subagent` tool calls whose `subagent_id:` output matched a
    // `subagent_spawned` event that arrived BEFORE or AFTER the tool_call_update.
    link_remaining_spawn_tool_calls(&mut turns, &subagent_index);

    // Finalize drafts into CanonicalTurns with strictly unique turn keys, item keys,
    // clamped non-overlapping timestamps, and bounded terminal-log hydration.
    let mut final_turns: Vec<CanonicalTurn> = Vec::with_capacity(turns.len());
    let mut subagent_refs: Vec<GrokSubagentEventRef> = Vec::new();
    let mut seen_turn_keys: HashSet<String> = HashSet::new();
    let mut seen_item_keys: HashSet<String> = HashSet::new();
    let mut total_tool_calls = 0usize;

    for (t_pos, draft_turn) in turns.into_iter().enumerate() {
        let ordinal = (t_pos + 1) as u32;
        let mut turn_key = draft_turn.native_turn_key;
        if !seen_turn_keys.insert(turn_key.clone()) {
            turn_key = format!("{turn_key}:{ordinal}");
            seen_turn_keys.insert(turn_key.clone());
        }

        let mut items: Vec<CanonicalItem> = Vec::new();

        for draft_item in draft_turn.items {
            match draft_item {
                DraftItem::Ready(mut item) => {
                    ensure_unique_item_key(&mut item, &mut seen_item_keys);
                    items.push(item);
                }
                DraftItem::Tool(tc) => {
                    // Skip `spawn_subagent` tool calls that were already linked to a richer
                    // `CanonicalItem::Subagent` card for the same child session.
                    if tc.linked_subagent_id.is_some() {
                        continue;
                    }
                    total_tool_calls += 1;
                    let finalized = finalize_tool_call(tc, session_dir, &mut warnings);
                    for mut item in finalized {
                        ensure_unique_item_key(&mut item, &mut seen_item_keys);
                        items.push(item);
                    }
                }
                DraftItem::Subagent(sa) => {
                    let item_index = items.len();
                    subagent_refs.push(GrokSubagentEventRef {
                        child_session_id: sa.child_session_id.clone(),
                        turn_index: final_turns.len(),
                        item_index,
                        tool_call_id: sa.tool_call_id.clone(),
                        subagent_type: sa.agent_type.clone(),
                        description: Some(sa.title.clone()),
                        prompt: (!sa.prompt.is_empty()).then_some(sa.prompt.clone()),
                        output: sa.result.clone(),
                        status: sa.status,
                        started_at: sa.started_at,
                        completed_at: sa.completed_at,
                    });
                    items.push(CanonicalItem::Subagent(CanonicalSubagent {
                        native_agent_id: sa.child_session_id,
                        tool_use_id: sa.tool_call_id,
                        title: sa.title,
                        agent_type: sa.agent_type,
                        model: None,
                        prompt: sa.prompt,
                        result: sa.result,
                        attachments: Vec::new(),
                        status: sa.status,
                        started_at: sa.started_at,
                        completed_at: sa.completed_at,
                        child_session: None,
                    }));
                }
            }
        }

        let started_at = draft_turn.started_at;
        let completed_at = draft_turn.completed_at.max(started_at);

        // Skip completely empty turns with no user text, no attachments, and no items.
        if draft_turn.user_text.trim().is_empty()
            && draft_turn.user_attachments.is_empty()
            && items.is_empty()
        {
            continue;
        }

        let last_context_usage = draft_turn.last_context_usage.or_else(|| {
            draft_turn
                .last_snapshot_tokens
                .map(|snap_tokens| TokenUsage {
                    input_tokens: snap_tokens,
                    output_tokens: 0,
                    cached_input_tokens: 0,
                    cache_creation_tokens: 0,
                    reasoning_tokens: 0,
                    max_context_tokens,
                    models: vec![draft_turn.model_selection.model.clone()],
                })
        });
        if let Some(ref ctx) = last_context_usage {
            latest_context_usage = Some(ctx.clone());
        }

        final_turns.push(CanonicalTurn {
            ordinal,
            native_turn_key: turn_key,
            native_last_assistant_uuid: draft_turn.prompt_id,
            user_message_id_key: draft_turn.user_message_id_key,
            user_text: draft_turn.user_text,
            user_attachments: draft_turn.user_attachments,
            is_compact_summary: draft_turn.is_compact_summary,
            started_at,
            completed_at,
            model_selection: draft_turn.model_selection,
            token_usage: draft_turn.token_usage,
            last_context_usage,
            items,
        });
    }

    // Re-number ordinals densely after any empty-turn filtering and clamp non-final turn
    // timestamps so consecutive runs never overlap.
    for (idx, turn) in final_turns.iter_mut().enumerate() {
        turn.ordinal = (idx + 1) as u32;
    }
    for i in 0..final_turns.len().saturating_sub(1) {
        let next_start = final_turns[i + 1].started_at;
        if final_turns[i].completed_at > next_start {
            final_turns[i].completed_at = next_start.max(final_turns[i].started_at);
        }
    }

    Ok(ParsedGrokUpdates {
        turns: final_turns,
        interaction_mode,
        latest_model,
        is_t3_originated,
        subagent_refs,
        first_timestamp,
        last_timestamp,
        latest_context_usage,
        total_cost_usd_ticks,
        tool_call_count: total_tool_calls,
        warnings,
    })
}

fn ensure_active_turn_idx(
    turns: &mut Vec<DraftTurn>,
    rewind_epoch: u32,
    default_model: &ModelSelection,
    ts: DateTime<Utc>,
    line_idx: usize,
    event_id: Option<&str>,
) -> usize {
    if turns.is_empty() {
        let suffix = event_id
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("line:{}", line_idx + 1));
        turns.push(DraftTurn {
            prompt_index: 0,
            native_turn_key: format!("grok-turn:{rewind_epoch}:{suffix}"),
            prompt_id: None,
            user_message_id_key: format!("user:{rewind_epoch}:{suffix}"),
            user_text: "[Continued session]".to_string(),
            user_attachments: Vec::new(),
            is_compact_summary: false,
            started_at: ts,
            completed_at: ts,
            model_selection: default_model.clone(),
            token_usage: None,
            last_context_usage: None,
            last_snapshot_tokens: None,
            items: Vec::new(),
            has_non_user_output: true,
            error_count: 0,
            last_todo_signature: None,
        });
    }
    turns.len() - 1
}

fn ensure_active_turn<'a>(
    turns: &'a mut Vec<DraftTurn>,
    rewind_epoch: u32,
    default_model: &ModelSelection,
    ts: DateTime<Utc>,
    line_idx: usize,
    event_id: Option<&str>,
) -> &'a mut DraftTurn {
    let idx = ensure_active_turn_idx(turns, rewind_epoch, default_model, ts, line_idx, event_id);
    &mut turns[idx]
}

fn rebuild_indices(
    turns: &[DraftTurn],
    tool_index: &mut HashMap<String, (usize, usize)>,
    task_to_tool_call: &mut HashMap<String, String>,
    subagent_index: &mut HashMap<String, (usize, usize)>,
) {
    tool_index.clear();
    task_to_tool_call.clear();
    subagent_index.clear();
    for (ti, turn) in turns.iter().enumerate() {
        for (ii, item) in turn.items.iter().enumerate() {
            match item {
                DraftItem::Tool(tc) => {
                    tool_index.insert(tc.tool_call_id.clone(), (ti, ii));
                    if let Some(ref bg_id) = tc.background_task_id {
                        task_to_tool_call.insert(bg_id.clone(), tc.tool_call_id.clone());
                    }
                }
                DraftItem::Subagent(sa) => {
                    subagent_index.insert(sa.child_session_id.clone(), (ti, ii));
                }
                DraftItem::Ready(_) => {}
            }
        }
    }
}

fn link_remaining_spawn_tool_calls(
    turns: &mut [DraftTurn],
    subagent_index: &HashMap<String, (usize, usize)>,
) {
    let mut updates: Vec<(usize, usize, String, Option<String>)> = Vec::new();
    for turn in turns.iter_mut() {
        for item in &mut turn.items {
            if let DraftItem::Tool(tc) = item
                && tc.tool_name == "spawn_subagent"
                && tc.linked_subagent_id.is_none()
            {
                for out in &tc.text_outputs {
                    if let Some(cid) = extract_subagent_id_from_text(out)
                        && let Some(&(st, si)) = subagent_index.get(&cid)
                    {
                        tc.linked_subagent_id = Some(cid);
                        let prompt = tc
                            .raw_input
                            .get("prompt")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        updates.push((st, si, tc.tool_call_id.clone(), prompt));
                        break;
                    }
                }
            }
        }
    }
    for (st, si, tcid, prompt) in updates {
        if let Some(DraftItem::Subagent(sa)) = turns.get_mut(st).and_then(|t| t.items.get_mut(si)) {
            if sa.tool_call_id.is_none() {
                sa.tool_call_id = Some(tcid);
            }
            if sa.prompt.is_empty()
                && let Some(p) = prompt
            {
                sa.prompt = p;
            }
        }
    }
}

fn extract_subagent_id_from_text(text: &str) -> Option<String> {
    for line in text.lines() {
        if let Some(rest) = line.trim().strip_prefix("subagent_id:") {
            let id = rest.trim();
            if !id.is_empty() {
                return Some(id.to_string());
            }
        }
    }
    None
}

fn merge_tool_call_update(
    draft: &mut ToolCallDraft,
    upd: &Value,
    ts: DateTime<Utc>,
    warnings: &mut Vec<String>,
) {
    draft.completed_at = draft.completed_at.max(ts);
    if let Some(k) = upd
        .get("kind")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        draft.acp_kind = k.to_string();
    }
    if let Some(t) = upd
        .get("title")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        draft.title = t.to_string();
    }
    if let Some(meta_tool) = upd.pointer("/_meta/x.ai~1tool") {
        if let Some(n) = meta_tool.get("name").and_then(Value::as_str)
            && !n.is_empty()
        {
            draft.tool_name = n.to_string();
        }
        if let Some(ns) = meta_tool.get("namespace").and_then(Value::as_str) {
            draft.namespace = Some(ns.to_string());
        }
    }
    if let Some(ri) = upd.get("rawInput")
        && !ri.is_null()
        && draft.raw_input.is_null()
    {
        draft.raw_input = ri.clone();
    }
    let locs = extract_locations(upd.get("locations"));
    if !locs.is_empty() {
        draft.locations = locs;
    }
    if is_tool_cancelled(upd) {
        draft.cancelled = true;
    }
    // Never let a late `tool_call_update` (e.g. "moved to background" `completed`) overwrite
    // the authoritative exit/kill status already reported by `task_completed`.
    if !draft.background_completed
        && let Some(st) = parse_tool_status(upd)
    {
        draft.status = Some(if draft.cancelled && st == ItemStatus::Failed {
            ItemStatus::Interrupted
        } else {
            st
        });
    }

    if let Some(arr) = upd.get("content").and_then(Value::as_array) {
        for (idx, block) in arr.iter().enumerate() {
            let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
            match btype {
                "diff" => {
                    let path = block
                        .get("path")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let old_text = block
                        .get("oldText")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let new_text = block
                        .get("newText")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if !path.is_empty() {
                        // Replace earlier preview diff for the same path with the latest one.
                        if let Some(prev) = draft.diffs.iter_mut().find(|d| d.path == path) {
                            prev.old_text = old_text;
                            prev.new_text = new_text;
                        } else {
                            draft.diffs.push(DiffPatch {
                                path,
                                old_text,
                                new_text,
                            });
                        }
                    }
                }
                "content" => {
                    let inner = block.get("content");
                    let (txt, atts) = extract_content_text_and_attachments(
                        inner,
                        &format!("{}-out-{idx}", draft.tool_call_id),
                        warnings,
                    );
                    if !txt.is_empty() {
                        draft.text_outputs.push(txt);
                    }
                    draft.attachments.extend(atts);
                }
                "text" | "image" => {
                    let (txt, atts) = extract_content_text_and_attachments(
                        Some(block),
                        &format!("{}-out-{idx}", draft.tool_call_id),
                        warnings,
                    );
                    if !txt.is_empty() {
                        draft.text_outputs.push(txt);
                    }
                    draft.attachments.extend(atts);
                }
                _ => {}
            }
        }
    }

    if let Some(ro) = upd.get("rawOutput")
        && !ro.is_null()
    {
        draft.raw_output = Some(ro.clone());
    }

    if draft.emitted_todo_steps.is_none()
        && let Some(steps) = extract_todos_from_value(upd.get("rawInput").unwrap_or(&Value::Null))
    {
        draft.emitted_todo_steps = Some(steps);
    }
}

fn finalize_tool_call(
    draft: ToolCallDraft,
    session_dir: Option<&Path>,
    warnings: &mut Vec<String>,
) -> Vec<CanonicalItem> {
    let status = if draft.cancelled {
        ItemStatus::Interrupted
    } else {
        // Never default a missing or in-progress status to Completed.
        draft.status.unwrap_or(ItemStatus::Interrupted)
    };
    let started_at = draft.started_at;
    let completed_at = draft.completed_at.max(started_at);

    // 1. TodoWrite -> CanonicalItem::TodoList
    if draft.tool_name == "todo_write"
        && let Some(ref steps) = draft.emitted_todo_steps
        && !steps.is_empty()
    {
        return vec![CanonicalItem::TodoList {
            native_key: draft.tool_call_id,
            steps: steps.clone(),
            started_at,
            completed_at,
        }];
    }

    // 2. Command execution (`run_terminal_command`, `monitor`, or ACP kind == "execute")
    if matches!(
        draft.tool_name.as_str(),
        "run_terminal_command" | "monitor" | "bash" | "shell"
    ) || draft.acp_kind == "execute"
    {
        let command = draft
            .raw_input
            .get("command")
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .unwrap_or_else(|| draft.title.clone());
        let description = draft
            .raw_input
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        // If the first text output is just the description echoed on the initial progress update,
        // avoid duplicating it as stdout when real output follows.
        let mut out_parts: Vec<String> = draft
            .text_outputs
            .into_iter()
            .filter(|t| description.as_deref() != Some(t.trim()))
            .collect();

        if out_parts.is_empty()
            && let Some(ro_text) = draft.raw_output.as_ref().and_then(extract_raw_output_text)
        {
            out_parts.push(ro_text);
        }

        if out_parts.is_empty()
            && let Some(sdir) = session_dir
            && let Some(log_text) = read_contained_terminal_log(sdir, &draft.tool_call_id, warnings)
        {
            out_parts.push(log_text);
        }

        let output = if out_parts.is_empty() {
            None
        } else {
            Some(out_parts.join("\n"))
        };

        return vec![CanonicalItem::CommandExecution {
            native_key: draft.tool_call_id,
            command,
            description,
            output,
            attachments: draft.attachments,
            status,
            started_at,
            completed_at,
        }];
    }

    // 3. File edits (`search_replace`, `write`, `edit_file`, or ACP diff content)
    if !draft.diffs.is_empty()
        || matches!(
            draft.tool_name.as_str(),
            "search_replace" | "write" | "write_file" | "edit_file"
        )
        || draft.acp_kind == "edit"
    {
        if !draft.diffs.is_empty() {
            let multi = draft.diffs.len() > 1;
            return draft
                .diffs
                .into_iter()
                .enumerate()
                .map(|(idx, d)| {
                    let op = if d.old_text.is_empty() {
                        "create"
                    } else if d.new_text.is_empty() {
                        "delete"
                    } else {
                        "modify"
                    };
                    let diff_str = build_unified_diff(&d.path, &d.old_text, &d.new_text);
                    let key = if multi {
                        format!("{}:diff:{idx}", draft.tool_call_id)
                    } else {
                        draft.tool_call_id.clone()
                    };
                    CanonicalItem::FileChange {
                        native_key: key,
                        file_name: d.path,
                        operation: op.to_string(),
                        diff_str,
                        status,
                        started_at,
                        completed_at,
                    }
                })
                .collect();
        }
        // Fallback when a write/search_replace failed before emitting a diff block (e.g. rejected in plan mode).
        let file_name = draft
            .raw_input
            .get("file_path")
            .or_else(|| draft.raw_input.get("path"))
            .and_then(Value::as_str)
            .or_else(|| draft.locations.first().map(String::as_str))
            .unwrap_or("unknown")
            .to_string();
        let old_str = draft
            .raw_input
            .get("old_string")
            .and_then(Value::as_str)
            .unwrap_or("");
        let new_str = draft
            .raw_input
            .get("new_string")
            .or_else(|| draft.raw_input.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let op = if draft.tool_name == "write" || old_str.is_empty() {
            "create"
        } else {
            "modify"
        };
        let mut diff_str = build_unified_diff(&file_name, old_str, new_str);
        if !draft.text_outputs.is_empty() && status != ItemStatus::Completed {
            diff_str = draft.text_outputs.join("\n");
        }
        return vec![CanonicalItem::FileChange {
            native_key: draft.tool_call_id,
            file_name,
            operation: op.to_string(),
            diff_str,
            status,
            started_at,
            completed_at,
        }];
    }

    // 4. Web search & web fetch
    let is_web = matches!(draft.tool_name.as_str(), "web_fetch" | "web_search")
        || draft.tool_name.starts_with("Web search")
        || draft.acp_kind == "fetch"
        || draft
            .raw_input
            .get("variant")
            .and_then(Value::as_str)
            .is_some_and(|v| matches!(v, "WebSearch" | "WebFetch"));
    if is_web {
        let output = build_tool_output_value(&draft.text_outputs, draft.raw_output.as_ref());
        let tool_name = if draft.tool_name.starts_with("Web search") {
            "web_search".to_string()
        } else {
            draft.tool_name
        };
        return vec![CanonicalItem::WebSearch {
            native_key: draft.tool_call_id,
            tool_name,
            input: sanitize_tool_input(draft.raw_input, &draft.title),
            output,
            attachments: draft.attachments,
            status,
            started_at,
            completed_at,
        }];
    }

    // 5. All other tools (`read_file`, `list_dir`, `grep`, `search_tool`, `use_tool` MCP,
    // `get_command_or_subagent_output`, `kill_command_or_subagent`, `workflow`, `exit_plan_mode`, etc.)
    let tool_name = resolve_display_tool_name(&draft);
    let output = build_tool_output_value(&draft.text_outputs, draft.raw_output.as_ref());
    let input = if draft.tool_name == "use_tool"
        && let Some(inner_in) = draft.raw_input.get("tool_input")
    {
        inner_in.clone()
    } else {
        sanitize_tool_input(draft.raw_input, &draft.title)
    };

    vec![CanonicalItem::DynamicTool {
        native_key: draft.tool_call_id,
        tool_name,
        input,
        output,
        attachments: draft.attachments,
        status,
        started_at,
        completed_at,
    }]
}

fn resolve_display_tool_name(draft: &ToolCallDraft) -> String {
    if draft.tool_name == "use_tool" {
        if let Some(ro) = draft.raw_output.as_ref()
            && ro.get("type").and_then(Value::as_str) == Some("MCP")
            && let (Some(srv), Some(tn)) = (
                ro.get("server_name").and_then(Value::as_str),
                ro.get("tool_name").and_then(Value::as_str),
            )
        {
            return format!("mcp__{srv}__{tn}");
        }
        if let Some(tn) = draft.raw_input.get("tool_name").and_then(Value::as_str)
            && !tn.is_empty()
        {
            return if tn.contains("__") {
                format!("mcp__{tn}")
            } else {
                tn.to_string()
            };
        }
    }
    if let Some(ns) = draft.namespace.as_deref()
        && !ns.is_empty()
        && ns != "grok_build"
    {
        return format!("mcp__{ns}__{}", draft.tool_name);
    }
    draft.tool_name.clone()
}

fn sanitize_tool_input(raw_input: Value, title: &str) -> Value {
    if raw_input.is_null() {
        json!({ "title": title })
    } else {
        raw_input
    }
}

fn build_tool_output_value(text_outputs: &[String], raw_output: Option<&Value>) -> Option<Value> {
    if !text_outputs.is_empty() {
        return Some(Value::String(text_outputs.join("\n")));
    }
    let ro = raw_output?;
    if let Some(txt) = extract_raw_output_text(ro) {
        return Some(Value::String(txt));
    }
    Some(ro.clone())
}

fn extract_raw_output_text(ro: &Value) -> Option<String> {
    if let Some(s) = ro.as_str() {
        return (!s.is_empty()).then(|| s.to_string());
    }
    let obj = ro.as_object()?;

    // Bash: `output` can be a byte array `[100, 114, ...]` or a string.
    if let Some(out) = obj.get("output") {
        if let Some(s) = decode_string_or_byte_array(out) {
            return Some(s);
        }
        if let Some(inner) = out.as_object() {
            if let Some(ok) = inner.get("OkayOutput").and_then(Value::as_str) {
                return Some(ok.to_string());
            }
            if let Some(err) = inner.get("ErrorOutput").and_then(Value::as_str) {
                return Some(err.to_string());
            }
        }
    }

    // GrepSearch: `stdout` / `stderr` byte arrays or strings.
    let stdout = obj.get("stdout").and_then(decode_string_or_byte_array);
    let stderr = obj.get("stderr").and_then(decode_string_or_byte_array);
    if stdout.is_some() || stderr.is_some() {
        let mut parts = Vec::new();
        if let Some(s) = stdout.filter(|s| !s.is_empty()) {
            parts.push(s);
        }
        if let Some(s) = stderr.filter(|s| !s.is_empty()) {
            parts.push(s);
        }
        if !parts.is_empty() {
            return Some(parts.join("\n"));
        }
    }

    // ListDir: `Content.content` or `NotFound`
    if let Some(c) = obj
        .get("Content")
        .and_then(|v| v.get("content"))
        .and_then(Value::as_str)
    {
        return Some(c.to_string());
    }
    if let Some(nf) = obj.get("NotFound").and_then(Value::as_str) {
        return Some(nf.to_string());
    }

    // Text: `{ type: "Text", text: "..." }`
    if let Some(t) = obj.get("text").and_then(Value::as_str)
        && !t.is_empty()
    {
        return Some(t.to_string());
    }

    // KillTask: `Result.message`
    if let Some(m) = obj
        .get("Result")
        .and_then(|v| v.get("message"))
        .and_then(Value::as_str)
    {
        return Some(m.to_string());
    }

    // Generic error message
    if let Some(m) = obj.get("message").and_then(Value::as_str)
        && !m.is_empty()
    {
        return Some(m.to_string());
    }

    None
}

fn decode_string_or_byte_array(v: &Value) -> Option<String> {
    if let Some(s) = v.as_str() {
        return (!s.is_empty()).then(|| s.to_string());
    }
    let arr = v.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let mut bytes = Vec::with_capacity(arr.len().min(MAX_TERMINAL_LOG_BYTES as usize));
    for elem in arr.iter().take(MAX_TERMINAL_LOG_BYTES as usize) {
        let b = elem.as_u64()?;
        if b > 255 {
            return None;
        }
        bytes.push(b as u8);
    }
    let text = String::from_utf8_lossy(&bytes).into_owned();
    (!text.is_empty()).then_some(text)
}

fn read_contained_terminal_log(
    session_dir: &Path,
    tool_call_id: &str,
    warnings: &mut Vec<String>,
) -> Option<String> {
    if tool_call_id.is_empty()
        || tool_call_id.contains('/')
        || tool_call_id.contains('\\')
        || tool_call_id.contains("..")
        || tool_call_id.contains('\0')
    {
        return None;
    }
    let term_dir = session_dir.join("terminal");
    let candidate = term_dir.join(format!("{tool_call_id}.log"));
    if fs::symlink_metadata(&candidate).is_err() {
        return None;
    }
    let Some(resolved) = resolve_contained_regular_file_anchored(
        Some(session_dir),
        &candidate,
        &term_dir,
        expected_owner_uid(session_dir),
    ) else {
        warnings.push(format!(
            "refused unsafe Grok Build terminal log {}",
            candidate.display()
        ));
        return None;
    };
    let bytes = read_bounded_bytes(&resolved, MAX_TERMINAL_LOG_BYTES).ok()?;
    let text = String::from_utf8_lossy(&bytes).into_owned();
    (!text.trim().is_empty()).then_some(text)
}

fn read_contained_plan_md(session_dir: &Path) -> Option<String> {
    let candidate = session_dir.join("plan.md");
    if !is_regular_non_symlink_file(&candidate)
        || !has_no_symlink_chain(session_dir, &candidate)
        || !check_owner_uid(&candidate, session_dir)
    {
        return None;
    }
    let bytes = read_bounded_bytes(&candidate, MAX_PLAN_MD_BYTES).ok()?;
    let text = String::from_utf8_lossy(&bytes).into_owned();
    (!text.trim().is_empty()).then_some(text)
}

fn build_unified_diff(path: &str, old_text: &str, new_text: &str) -> String {
    let diff = TextDiff::from_lines(old_text, new_text);
    diff.unified_diff()
        .context_radius(3)
        .header(&format!("a/{path}"), &format!("b/{path}"))
        .to_string()
}

fn parse_tool_status(upd: &Value) -> Option<ItemStatus> {
    match upd.get("status").and_then(Value::as_str)? {
        "completed" => Some(ItemStatus::Completed),
        "failed" => Some(ItemStatus::Failed),
        "cancelled" | "interrupted" => Some(ItemStatus::Interrupted),
        _ => None,
    }
}

fn is_tool_cancelled(upd: &Value) -> bool {
    upd.pointer("/_meta/toolNotRun")
        .and_then(Value::as_str)
        .is_some_and(|s| s.eq_ignore_ascii_case("cancelled"))
}

fn extract_locations(v: Option<&Value>) -> Vec<String> {
    let Some(arr) = v.and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| item.get("path").and_then(Value::as_str))
        .map(ToString::to_string)
        .collect()
}

fn extract_plan_entries(v: Option<&Value>) -> Vec<TodoStep> {
    let Some(arr) = v.and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .enumerate()
        .filter_map(|(idx, e)| {
            let text = e
                .get("content")
                .or_else(|| e.get("text"))
                .and_then(Value::as_str)?
                .trim();
            if text.is_empty() {
                return None;
            }
            let id = e
                .get("id")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("step-{}", idx + 1));
            let status =
                normalize_todo_status(e.get("status").and_then(Value::as_str).unwrap_or("pending"));
            Some(TodoStep {
                id,
                text: text.to_string(),
                status,
            })
        })
        .collect()
}

fn extract_todos_from_value(v: &Value) -> Option<Vec<TodoStep>> {
    let steps = extract_plan_entries(v.get("todos"));
    (!steps.is_empty()).then_some(steps)
}

fn normalize_todo_status(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "completed" | "done" => "completed".to_string(),
        "in_progress" | "in-progress" | "active" => "in_progress".to_string(),
        _ => "pending".to_string(),
    }
}

fn todo_signature(steps: &[TodoStep]) -> String {
    steps
        .iter()
        .map(|s| format!("{}:{}", s.status, s.text))
        .collect::<Vec<_>>()
        .join("\n")
}

fn extract_content_text_and_attachments(
    content: Option<&Value>,
    slot_prefix: &str,
    warnings: &mut Vec<String>,
) -> (String, Vec<CanonicalAttachment>) {
    let Some(val) = content else {
        return (String::new(), Vec::new());
    };
    let mut text = String::new();
    let mut attachments = Vec::new();

    match val {
        Value::String(s) => text.push_str(s),
        Value::Object(_) => {
            extract_single_content_block(val, slot_prefix, 0, &mut text, &mut attachments, warnings)
        }
        Value::Array(arr) => {
            for (idx, item) in arr.iter().enumerate() {
                extract_single_content_block(
                    item,
                    slot_prefix,
                    idx,
                    &mut text,
                    &mut attachments,
                    warnings,
                );
            }
        }
        _ => {}
    }

    (text, attachments)
}

fn extract_single_content_block(
    block: &Value,
    slot_prefix: &str,
    idx: usize,
    text: &mut String,
    attachments: &mut Vec<CanonicalAttachment>,
    warnings: &mut Vec<String>,
) {
    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
    match btype {
        "text" => {
            if let Some(t) = block.get("text").and_then(Value::as_str) {
                text.push_str(t);
            }
        }
        "image" => {
            if let Some(data_b64) = block.get("data").and_then(Value::as_str) {
                let mime = block
                    .get("mimeType")
                    .or_else(|| block.get("mime_type"))
                    .and_then(Value::as_str)
                    .unwrap_or("image/png");
                if let Some(att) = decode_inline_base64_image(
                    data_b64,
                    mime,
                    &format!("{slot_prefix}:img:{idx}"),
                    warnings,
                ) {
                    attachments.push(att);
                }
            }
        }
        _ => {
            if let Some(t) = block.get("text").and_then(Value::as_str) {
                text.push_str(t);
            }
        }
    }
}

fn decode_inline_base64_image(
    raw_data: &str,
    mime_type: &str,
    slot_key: &str,
    warnings: &mut Vec<String>,
) -> Option<CanonicalAttachment> {
    let trimmed = raw_data.trim();
    if trimmed.is_empty() {
        return None;
    }
    let payload = if let Some(rest) = trimmed.strip_prefix("data:") {
        rest.split_once(";base64,").map(|(_, b)| b)?
    } else {
        trimmed
    };
    if payload.len() > (MAX_INLINE_IMAGE_BYTES * 4) / 3 + 16 {
        warnings.push(format!(
            "skipping oversized inline Grok Build image attachment ({slot_key})"
        ));
        return None;
    }
    let bytes = match base64::engine::general_purpose::STANDARD.decode(payload) {
        Ok(b) if !b.is_empty() && b.len() <= MAX_INLINE_IMAGE_BYTES => b,
        _ => {
            warnings.push(format!(
                "failed to decode inline Grok Build image attachment ({slot_key})"
            ));
            return None;
        }
    };
    let ext = match mime_type {
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        _ => "png",
    };
    let sha = sha256_bytes(&bytes);
    Some(CanonicalAttachment {
        slot_key: slot_key.to_string(),
        kind: AttachmentKind::Image,
        name: format!("grok-image-{}.{ext}", &sha.as_str()[..8]),
        mime_type: mime_type.to_string(),
        bytes,
        sha256: sha,
    })
}

fn unwrap_interjection_text(raw: &str) -> String {
    if let Some(start) = raw.find("<user_query>")
        && let Some(end_rel) = raw[start + "<user_query>".len()..].find("</user_query>")
    {
        let inner = &raw[start + "<user_query>".len()..start + "<user_query>".len() + end_rel];
        let trimmed = inner.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    raw.trim().to_string()
}

fn strip_system_reminder_tags(raw: &str) -> String {
    raw.replace("<system-reminder>", "")
        .replace("</system-reminder>", "")
        .trim()
        .to_string()
}

fn extract_error_string(v: Option<&Value>) -> Option<String> {
    let val = v?;
    if val.is_null() {
        return None;
    }
    if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        return (!trimmed.is_empty()).then(|| trimmed.to_string());
    }
    if let Some(obj) = val.as_object() {
        let base = obj
            .get("message")
            .or_else(|| obj.get("error"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let detail = obj
            .get("data")
            .and_then(|d| {
                d.as_str()
                    .or_else(|| d.get("message").and_then(Value::as_str))
                    .or_else(|| d.get("error").and_then(Value::as_str))
            })
            .map(str::trim)
            .filter(|s| !s.is_empty());

        match (base, detail) {
            (Some(b), Some(d)) if !b.contains(d) => return Some(format!("{b}: {d}")),
            (Some(b), _) => return Some(b.to_string()),
            (None, Some(d)) => return Some(d.to_string()),
            (None, None) => {}
        }
    }
    let rendered = val.to_string();
    (!rendered.is_empty() && rendered != "{}").then_some(rendered)
}

fn parse_grok_usage(
    v: &Value,
    max_context_tokens: u64,
    fallback_model: &str,
) -> Option<(TokenUsage, u64)> {
    let obj = v.as_object()?;
    let input_tokens = obj.get("inputTokens").and_then(Value::as_u64).unwrap_or(0);
    let output_tokens = obj.get("outputTokens").and_then(Value::as_u64).unwrap_or(0);
    let cached_input_tokens = obj
        .get("cachedReadTokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_creation_tokens = obj
        .get("cacheCreationTokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning_tokens = obj
        .get("reasoningTokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cost_ticks = obj.get("costUsdTicks").and_then(Value::as_u64).unwrap_or(0);

    if input_tokens == 0 && output_tokens == 0 && cached_input_tokens == 0 {
        return None;
    }
    // Grok's `inputTokens` already includes `cachedReadTokens` (e.g. input=1.1M, cached=0.94M,
    // total=input+output). Store non-cached input in `input_tokens` so `used_context_tokens()`
    // doesn't double-count cached tokens.
    let uncached_input = input_tokens.saturating_sub(cached_input_tokens);

    let mut models = Vec::new();
    if let Some(mu) = obj.get("modelUsage").and_then(Value::as_object) {
        for k in mu.keys() {
            models.push(k.clone());
        }
        models.sort();
    }
    if models.is_empty() {
        models.push(fallback_model.to_string());
    }

    Some((
        TokenUsage {
            input_tokens: uncached_input,
            output_tokens,
            cached_input_tokens,
            cache_creation_tokens,
            reasoning_tokens,
            max_context_tokens,
            models,
        },
        cost_ticks,
    ))
}

pub(crate) fn extract_event_timestamp(obj: &Value) -> Option<DateTime<Utc>> {
    if let Some(us) = obj.get("timestamp_us").and_then(Value::as_i64)
        && let Some(dt) = DateTime::from_timestamp_micros(us)
    {
        return Some(dt);
    }
    if let Some(ms) = obj
        .pointer("/params/_meta/agentTimestampMs")
        .and_then(Value::as_i64)
        && let Some(dt) = Utc.timestamp_millis_opt(ms).single()
    {
        return Some(dt);
    }
    if let Some(sec) = obj.get("timestamp").and_then(Value::as_i64)
        && let Some(dt) = DateTime::from_timestamp(sec, 0)
    {
        return Some(dt);
    }
    None
}

fn ensure_unique_item_key(item: &mut CanonicalItem, seen: &mut HashSet<String>) {
    let key_slot: Option<&mut String> = match item {
        CanonicalItem::Reasoning { native_key, .. }
        | CanonicalItem::AssistantMessage { native_key, .. }
        | CanonicalItem::SteeringUserMessage { native_key, .. }
        | CanonicalItem::CommandExecution { native_key, .. }
        | CanonicalItem::FileChange { native_key, .. }
        | CanonicalItem::WebSearch { native_key, .. }
        | CanonicalItem::DynamicTool { native_key, .. }
        | CanonicalItem::TodoList { native_key, .. }
        | CanonicalItem::ProposedPlan { native_key, .. }
        | CanonicalItem::UserInputRequest { native_key, .. }
        | CanonicalItem::Compaction { native_key, .. }
        | CanonicalItem::Error { native_key, .. }
        | CanonicalItem::SystemNotice { native_key, .. } => Some(native_key),
        CanonicalItem::Subagent(_) => None,
    };
    if let Some(key) = key_slot
        && !seen.insert(key.clone())
    {
        let base = key.clone();
        let mut n = 2usize;
        while !seen.insert(format!("{base}:{n}")) {
            n += 1;
        }
        *key = format!("{base}:{n}");
    }
}
