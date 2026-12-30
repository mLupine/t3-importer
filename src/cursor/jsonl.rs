use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::{DateTime, FixedOffset, NaiveDate, NaiveDateTime, NaiveTime, TimeZone, Utc};
use serde_json::{Value, json};
use similar::TextDiff;

use crate::claude::path_guard::{
    expected_owner_uid, has_parent_dir_component, is_regular_non_symlink_dir,
    is_regular_non_symlink_file, resolve_contained_regular_file_anchored,
};
use crate::cursor::artifacts::read_bounded_bytes;
use crate::id::sha256_bytes;
use crate::model::{
    AttachmentKind, CanonicalAttachment, CanonicalItem, CanonicalSubagent, CanonicalTurn,
    InteractionMode, ItemStatus, ModelSelection, NativeSessionId, PullRequestRef, TodoStep,
};

const MAX_IMAGE_ATTACHMENT_BYTES: u64 = 25 * 1024 * 1024;

#[derive(Debug)]
pub struct ParsedCursorTranscript {
    pub turns: Vec<CanonicalTurn>,
    pub interaction_mode: InteractionMode,
    pub is_t3_originated: bool,
    pub subagent_refs: Vec<CursorSubagentCallRef>,
    pub referenced_plan_paths: Vec<PathBuf>,
    pub referenced_upload_paths: Vec<PathBuf>,
    pub observed_paths: Vec<PathBuf>,
    pub pull_requests: Vec<PullRequestRef>,
    pub first_timestamp: Option<DateTime<Utc>>,
    pub last_timestamp: Option<DateTime<Utc>>,
    pub tool_call_count: usize,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CursorSubagentCallRef {
    pub turn_index: usize,
    pub item_index: usize,
    pub prompt: String,
    pub description: Option<String>,
    pub subagent_type: Option<String>,
    pub model: Option<String>,
}

/// Fast heuristic for `--file` auto-detection: returns `true` when `path` looks like a
/// Cursor `agent-transcripts/<sid>/<sid>.jsonl` transcript.
pub fn looks_like_cursor_transcript(path: &Path) -> bool {
    if !is_regular_non_symlink_file(path) {
        return false;
    }
    if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
        return false;
    }
    let Ok(file) = File::open(path) else {
        return false;
    };
    let mut reader = BufReader::new(file);
    let mut raw_buf = Vec::new();
    let mut saw_cursor_record = false;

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
        let Some(obj) = v.as_object() else {
            continue;
        };

        // Immediately rule out Grok Build, Antigravity, Codex, and Claude Code JSONL formats.
        if obj.contains_key("method")
            || obj.contains_key("step_index")
            || obj.contains_key("uuid")
            || obj.contains_key("sessionId")
        {
            return false;
        }

        if let Some(ty) = obj.get("type").and_then(Value::as_str) {
            if ty == "turn_ended"
                && matches!(
                    obj.get("status").and_then(Value::as_str),
                    Some("success" | "error")
                )
            {
                saw_cursor_record = true;
                continue;
            }
            // Any other top-level `type` (`user`, `assistant`, `session_meta`, `response_item`, ...)
            // belongs to Claude Code / Codex / Antigravity, not Cursor transcripts.
            return false;
        }

        if matches!(
            obj.get("role").and_then(Value::as_str),
            Some("user" | "assistant")
        ) && obj
            .get("message")
            .and_then(|m| m.get("content"))
            .is_some_and(Value::is_array)
        {
            saw_cursor_record = true;
        }
    }

    saw_cursor_record
}

/// Extracts the native Cursor session ID from a standalone transcript file path.
pub fn probe_cursor_file_session_key(path: &Path) -> Option<String> {
    if !is_regular_non_symlink_file(path) {
        return None;
    }
    let stem = path.file_stem()?.to_str()?;
    NativeSessionId::new(stem)
        .ok()
        .map(NativeSessionId::into_inner)
}

/// Parses a Cursor `<sid>.jsonl` transcript into canonical turns, items, attachments,
/// subagent call refs, and sidecar path hints.
pub fn parse_cursor_transcript(
    transcript_path: &Path,
    project_dir: Option<&Path>,
    default_model: &ModelSelection,
    fallback_ts: DateTime<Utc>,
) -> Result<ParsedCursorTranscript> {
    let file = File::open(transcript_path)
        .with_context(|| format!("failed to open {}", transcript_path.display()))?;
    let mut reader = BufReader::new(file);

    let mut turns: Vec<CanonicalTurn> = Vec::new();
    let mut subagent_refs: Vec<CursorSubagentCallRef> = Vec::new();
    let mut interaction_mode = InteractionMode::Default;
    let mut is_t3_originated = false;
    let mut referenced_plan_paths: BTreeSet<PathBuf> = BTreeSet::new();
    let mut referenced_upload_paths: BTreeSet<PathBuf> = BTreeSet::new();
    let mut observed_paths: Vec<PathBuf> = Vec::new();
    let mut observed_path_set: BTreeSet<PathBuf> = BTreeSet::new();
    let mut pr_map: HashMap<String, PullRequestRef> = HashMap::new();
    let mut first_timestamp: Option<DateTime<Utc>> = None;
    let mut last_timestamp: Option<DateTime<Utc>> = None;
    let mut pending_timestamp: Option<DateTime<Utc>> = None;
    let mut tool_call_count = 0usize;
    let mut warnings: Vec<String> = Vec::new();

    // Maintain cumulative TodoWrite state across `merge: true` updates so merged items retain
    // their human-readable `content` text even when subsequent updates only send `{id, status}`.
    let mut todo_state: Vec<TodoStep> = Vec::new();
    let mut last_todo_signature: Option<String> = None;

    // Optional tool_use_id -> (turn_idx, item_idx) map for defensive `tool_result` hydration.
    let mut tool_id_index: HashMap<String, (usize, usize)> = HashMap::new();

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
                    transcript_path.display(),
                    line_idx + 1
                ));
                break;
            }
        }
        let cur_line = line_idx;
        line_idx += 1;

        let line = match std::str::from_utf8(&raw_buf) {
            Ok(s) => s,
            Err(err) => {
                warnings.push(format!(
                    "skipping invalid UTF-8 line {} in {}: {err}",
                    cur_line + 1,
                    transcript_path.display()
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
                cur_line + 1,
                transcript_path.display()
            ));
            continue;
        };

        // 1. Handle `turn_ended` status markers
        if obj.get("type").and_then(Value::as_str) == Some("turn_ended") {
            let status = obj.get("status").and_then(Value::as_str).unwrap_or("");
            if status == "error"
                && let Some(turn) = turns.last_mut()
            {
                let err_msg = obj
                    .get("error")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Turn failed")
                    .to_string();
                let ts = turn.completed_at;
                let cancelled = is_cancellation_error(&err_msg);
                turn.items.push(CanonicalItem::Error {
                    native_key: format!("line:{}:turn_ended", cur_line + 1),
                    title: if cancelled {
                        "Turn interrupted".to_string()
                    } else {
                        "Turn failed".to_string()
                    },
                    message: err_msg,
                    code: if cancelled {
                        "aborted".to_string()
                    } else {
                        "turn_error".to_string()
                    },
                    class: if cancelled {
                        "cancelled".to_string()
                    } else {
                        "provider_error".to_string()
                    },
                    retryable: false,
                    started_at: ts,
                    completed_at: ts,
                });
            }
            continue;
        }

        let Some(role) = obj.get("role").and_then(Value::as_str) else {
            continue;
        };
        let Some(content_arr) = obj
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_array)
        else {
            continue;
        };

        match role {
            "user" => {
                // Collect raw text blocks & any inline tool_result blocks.
                let mut raw_text_parts: Vec<String> = Vec::new();
                let mut handled_only_tool_results = false;
                let mut saw_tool_result = false;

                for blk in content_arr {
                    let Some(bobj) = blk.as_object() else {
                        continue;
                    };
                    match bobj.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if let Some(t) = bobj.get("text").and_then(Value::as_str) {
                                raw_text_parts.push(t.to_string());
                            }
                        }
                        Some("tool_result") => {
                            saw_tool_result = true;
                            if let Some(tid) = bobj.get("tool_use_id").and_then(Value::as_str)
                                && let Some(&(t_idx, i_idx)) = tool_id_index.get(tid)
                            {
                                apply_tool_result(&mut turns, t_idx, i_idx, bobj);
                            }
                        }
                        _ => {}
                    }
                }
                if saw_tool_result && raw_text_parts.is_empty() {
                    handled_only_tool_results = true;
                }
                if handled_only_tool_results {
                    continue;
                }

                let combined_raw = raw_text_parts.join("\n");
                if has_t3_origin_marker(&combined_raw) {
                    is_t3_originated = true;
                }

                let parsed_ts = extract_timestamp_tag(&combined_raw);
                let image_paths = extract_image_file_paths(&combined_raw);
                let upload_paths = extract_uploaded_doc_paths(&combined_raw);
                for up in upload_paths {
                    referenced_upload_paths.insert(up);
                }
                collect_plan_paths_from_text(&combined_raw, &mut referenced_plan_paths);

                let user_attachments = load_contained_image_attachments(
                    &image_paths,
                    project_dir,
                    cur_line + 1,
                    &mut warnings,
                );

                let extracted = extract_clean_user_query(&combined_raw);

                // Skip purely synthetic system-catalog bootstrap messages (`<available_subagent_types>`,
                // `<mcp_server_catalog>`, `<dynamic_tool_catalog>`, or bare `<timestamp>` with no text
                // and no images), while preserving any `<timestamp>` for the next real turn.
                if extracted.is_system_bootstrap && user_attachments.is_empty() {
                    if let Some(ts) = parsed_ts {
                        pending_timestamp = Some(ts);
                    }
                    continue;
                }
                if extracted.text.trim().is_empty() && user_attachments.is_empty() {
                    if let Some(ts) = parsed_ts {
                        pending_timestamp = Some(ts);
                    }
                    continue;
                }

                let turn_ts = parsed_ts
                    .or_else(|| pending_timestamp.take())
                    .unwrap_or_else(|| {
                        last_timestamp
                            .map(|prev| prev + chrono::Duration::seconds(1))
                            .unwrap_or(fallback_ts)
                    });
                if first_timestamp.is_none() {
                    first_timestamp = Some(turn_ts);
                }
                last_timestamp = Some(last_timestamp.map_or(turn_ts, |prev| prev.max(turn_ts)));

                collect_pr_urls(&extracted.text, turn_ts, &mut pr_map);

                let ordinal = (turns.len() + 1) as u32;
                let line_num = cur_line + 1;
                turns.push(CanonicalTurn {
                    ordinal,
                    native_turn_key: format!("cursor-turn:line:{line_num}"),
                    native_last_assistant_uuid: None,
                    user_message_id_key: format!("user:line:{line_num}"),
                    user_text: extracted.text,
                    user_attachments,
                    is_compact_summary: extracted.is_synthetic_continuation,
                    started_at: turn_ts,
                    completed_at: turn_ts,
                    model_selection: default_model.clone(),
                    token_usage: None,
                    last_context_usage: None,
                    items: Vec::new(),
                });
            }
            "assistant" => {
                // Ensure an active turn exists even if a transcript starts with an assistant line.
                if turns.is_empty() {
                    let ts = pending_timestamp.take().unwrap_or(fallback_ts);
                    if first_timestamp.is_none() {
                        first_timestamp = Some(ts);
                    }
                    last_timestamp = Some(ts);
                    turns.push(CanonicalTurn {
                        ordinal: 1,
                        native_turn_key: format!("cursor-turn:line:{}", cur_line + 1),
                        native_last_assistant_uuid: None,
                        user_message_id_key: format!("user:synthetic:line:{}", cur_line + 1),
                        user_text: "[Continued session]".to_string(),
                        user_attachments: Vec::new(),
                        is_compact_summary: true,
                        started_at: ts,
                        completed_at: ts,
                        model_selection: default_model.clone(),
                        token_usage: None,
                        last_context_usage: None,
                        items: Vec::new(),
                    });
                }

                let turn_idx = turns.len() - 1;
                let ts = turns[turn_idx].completed_at;
                let line_num = cur_line + 1;

                for (blk_idx, blk) in content_arr.iter().enumerate() {
                    let Some(bobj) = blk.as_object() else {
                        continue;
                    };
                    let blk_key = format!("line:{line_num}:blk:{blk_idx}");
                    match bobj.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            let text = bobj.get("text").and_then(Value::as_str).unwrap_or("");
                            if text.trim().is_empty() {
                                continue;
                            }
                            collect_pr_urls(text, ts, &mut pr_map);
                            collect_plan_paths_from_text(text, &mut referenced_plan_paths);

                            let turn = &mut turns[turn_idx];
                            turn.native_last_assistant_uuid = Some(blk_key.clone());
                            if let Some(CanonicalItem::AssistantMessage {
                                text: existing,
                                completed_at,
                                ..
                            }) = turn.items.last_mut()
                            {
                                if !existing.ends_with('\n') && !text.starts_with('\n') {
                                    existing.push_str("\n\n");
                                }
                                existing.push_str(text);
                                *completed_at = (*completed_at).max(ts);
                            } else {
                                turn.items.push(CanonicalItem::AssistantMessage {
                                    native_key: blk_key,
                                    text: text.to_string(),
                                    attachments: Vec::new(),
                                    started_at: ts,
                                    completed_at: ts,
                                });
                            }
                        }
                        Some("thinking") => {
                            let text = bobj
                                .get("thinking")
                                .or_else(|| bobj.get("text"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if text.trim().is_empty() {
                                continue;
                            }
                            let turn = &mut turns[turn_idx];
                            if let Some(CanonicalItem::Reasoning {
                                text: existing,
                                completed_at,
                                ..
                            }) = turn.items.last_mut()
                            {
                                existing.push_str("\n\n");
                                existing.push_str(text);
                                *completed_at = (*completed_at).max(ts);
                            } else {
                                turn.items.push(CanonicalItem::Reasoning {
                                    native_key: blk_key,
                                    text: text.to_string(),
                                    started_at: ts,
                                    completed_at: ts,
                                });
                            }
                        }
                        Some("tool_use") => {
                            tool_call_count += 1;
                            let tool_name =
                                bobj.get("name").and_then(Value::as_str).unwrap_or("tool");
                            let input = bobj.get("input").cloned().unwrap_or(Value::Null);
                            let explicit_tool_id = bobj
                                .get("id")
                                .and_then(Value::as_str)
                                .map(ToString::to_string);

                            collect_paths_from_tool_input(
                                tool_name,
                                &input,
                                &mut observed_paths,
                                &mut observed_path_set,
                                &mut referenced_plan_paths,
                            );

                            let mapped = map_cursor_tool_use(
                                &blk_key,
                                tool_name,
                                &input,
                                ts,
                                &mut interaction_mode,
                                &mut todo_state,
                                &mut last_todo_signature,
                                turn_idx,
                                turns[turn_idx].items.len(),
                                &mut subagent_refs,
                            );

                            let first_item_idx = turns[turn_idx].items.len();
                            turns[turn_idx].items.extend(mapped);
                            if let Some(tid) = explicit_tool_id
                                && turns[turn_idx].items.len() > first_item_idx
                            {
                                tool_id_index.insert(tid, (turn_idx, first_item_idx));
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    // Drop any empty turns that have neither user text/attachments nor assistant items.
    turns.retain(|t| {
        !t.user_text.trim().is_empty() || !t.user_attachments.is_empty() || !t.items.is_empty()
    });
    for (idx, turn) in turns.iter_mut().enumerate() {
        turn.ordinal = (idx + 1) as u32;
    }

    let mut pull_requests: Vec<PullRequestRef> = pr_map.into_values().collect();
    pull_requests.sort_by(|a, b| a.url.cmp(&b.url));

    Ok(ParsedCursorTranscript {
        turns,
        interaction_mode,
        is_t3_originated,
        subagent_refs,
        referenced_plan_paths: referenced_plan_paths.into_iter().collect(),
        referenced_upload_paths: referenced_upload_paths.into_iter().collect(),
        observed_paths,
        pull_requests,
        first_timestamp,
        last_timestamp,
        tool_call_count,
        warnings,
    })
}

#[allow(clippy::too_many_arguments)]
fn map_cursor_tool_use(
    blk_key: &str,
    tool_name: &str,
    input: &Value,
    ts: DateTime<Utc>,
    interaction_mode: &mut InteractionMode,
    todo_state: &mut Vec<TodoStep>,
    last_todo_signature: &mut Option<String>,
    turn_idx: usize,
    next_item_idx: usize,
    subagent_refs: &mut Vec<CursorSubagentCallRef>,
) -> Vec<CanonicalItem> {
    match tool_name {
        "Shell" => {
            let command = input
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let description = input
                .get("description")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            vec![CanonicalItem::CommandExecution {
                native_key: blk_key.to_string(),
                command,
                description,
                output: None,
                attachments: Vec::new(),
                status: ItemStatus::Completed,
                started_at: ts,
                completed_at: ts,
            }]
        }
        "StrReplace" => {
            let file_name = input
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            let old_str = input
                .get("old_string")
                .and_then(Value::as_str)
                .unwrap_or("");
            let new_str = input
                .get("new_string")
                .and_then(Value::as_str)
                .unwrap_or("");
            let operation = if old_str.is_empty() {
                "create"
            } else {
                "modify"
            };
            let diff_str = build_unified_diff(&file_name, old_str, new_str);
            vec![CanonicalItem::FileChange {
                native_key: blk_key.to_string(),
                file_name,
                operation: operation.to_string(),
                diff_str,
                status: ItemStatus::Completed,
                started_at: ts,
                completed_at: ts,
            }]
        }
        "Write" => {
            let file_name = input
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            let contents = input
                .get("contents")
                .or_else(|| input.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let diff_str = build_unified_diff(&file_name, "", contents);
            vec![CanonicalItem::FileChange {
                native_key: blk_key.to_string(),
                file_name,
                operation: "create".to_string(),
                diff_str,
                status: ItemStatus::Completed,
                started_at: ts,
                completed_at: ts,
            }]
        }
        "Delete" => {
            let file_name = input
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            vec![CanonicalItem::FileChange {
                native_key: blk_key.to_string(),
                file_name,
                operation: "delete".to_string(),
                diff_str: String::new(),
                status: ItemStatus::Completed,
                started_at: ts,
                completed_at: ts,
            }]
        }
        "ApplyPatch" => {
            let patch = input
                .as_str()
                .or_else(|| input.get("patch").and_then(Value::as_str))
                .or_else(|| input.get("input").and_then(Value::as_str))
                .unwrap_or("");
            parse_apply_patch_items(blk_key, patch, ts)
        }
        "TodoWrite" => {
            let merge = input.get("merge").and_then(Value::as_bool).unwrap_or(false);
            if let Some(arr) = input.get("todos").and_then(Value::as_array) {
                if !merge {
                    todo_state.clear();
                }
                for (i, item) in arr.iter().enumerate() {
                    let Some(obj) = item.as_object() else {
                        continue;
                    };
                    let id = obj
                        .get("id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                        .unwrap_or_else(|| format!("todo-{}", i + 1));
                    let content = obj
                        .get("content")
                        .or_else(|| obj.get("text"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string);
                    let status = obj
                        .get("status")
                        .and_then(Value::as_str)
                        .map(normalize_todo_status);

                    if let Some(existing) = todo_state.iter_mut().find(|s| s.id == id) {
                        if let Some(c) = content {
                            existing.text = c;
                        }
                        if let Some(st) = status {
                            existing.status = st.to_string();
                        }
                    } else {
                        todo_state.push(TodoStep {
                            text: content.unwrap_or_else(|| id.clone()),
                            id,
                            status: status.unwrap_or("pending").to_string(),
                        });
                    }
                }
            }

            if todo_state.is_empty() {
                return Vec::new();
            }
            let sig = todo_signature(todo_state);
            if last_todo_signature.as_deref() == Some(sig.as_str()) {
                return Vec::new();
            }
            *last_todo_signature = Some(sig);
            vec![CanonicalItem::TodoList {
                native_key: blk_key.to_string(),
                steps: todo_state.clone(),
                started_at: ts,
                completed_at: ts,
            }]
        }
        "CreatePlan" => {
            let name = input
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let overview = input
                .get("overview")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let plan_body = input
                .get("plan")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");

            // Seed todo_state from CreatePlan's todos so subsequent TodoWrite(merge=true) calls
            // that omit `content` still display human-readable step descriptions!
            if let Some(arr) = input.get("todos").and_then(Value::as_array) {
                for (i, td) in arr.iter().enumerate() {
                    if let Some(obj) = td.as_object() {
                        let id = obj
                            .get("id")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToString::to_string)
                            .unwrap_or_else(|| format!("plan-todo-{}", i + 1));
                        let text = obj
                            .get("content")
                            .or_else(|| obj.get("text"))
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToString::to_string)
                            .unwrap_or_else(|| id.clone());
                        let status = obj
                            .get("status")
                            .and_then(Value::as_str)
                            .map(normalize_todo_status)
                            .unwrap_or("pending")
                            .to_string();
                        if let Some(existing) = todo_state.iter_mut().find(|s| s.id == id) {
                            existing.text = text;
                        } else {
                            todo_state.push(TodoStep { id, text, status });
                        }
                    }
                }
            }

            let markdown = if !plan_body.is_empty() {
                if let Some(title) = name
                    && !plan_body.starts_with('#')
                {
                    format!("# {title}\n\n{plan_body}")
                } else {
                    plan_body.to_string()
                }
            } else {
                let mut md = String::new();
                if let Some(title) = name {
                    md.push_str(&format!("# {title}\n\n"));
                }
                if let Some(ov) = overview {
                    md.push_str(ov);
                }
                md
            };

            if markdown.trim().is_empty() {
                Vec::new()
            } else {
                vec![CanonicalItem::ProposedPlan {
                    native_key: blk_key.to_string(),
                    markdown,
                    started_at: ts,
                    completed_at: ts,
                }]
            }
        }
        "AskQuestion" | "ask_question" => {
            let questions = normalize_ask_questions(input);
            vec![CanonicalItem::UserInputRequest {
                native_key: blk_key.to_string(),
                questions,
                answer: None,
                started_at: ts,
                completed_at: ts,
            }]
        }
        "WebSearch" | "WebFetch" => {
            vec![CanonicalItem::WebSearch {
                native_key: blk_key.to_string(),
                tool_name: tool_name.to_string(),
                input: input.clone(),
                output: None,
                attachments: Vec::new(),
                status: ItemStatus::Completed,
                started_at: ts,
                completed_at: ts,
            }]
        }
        "Subagent" | "Task" => {
            let description = input
                .get("description")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let prompt = input
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let subagent_type = input
                .get("subagent_type")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let model = input
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("default"))
                .map(ToString::to_string);
            let title = description
                .clone()
                .or_else(|| subagent_type.clone().map(|t| format!("Subagent ({t})")))
                .unwrap_or_else(|| "Subagent".to_string());

            subagent_refs.push(CursorSubagentCallRef {
                turn_index: turn_idx,
                item_index: next_item_idx,
                prompt: prompt.clone(),
                description,
                subagent_type: subagent_type.clone(),
                model: model.clone(),
            });

            vec![CanonicalItem::Subagent(CanonicalSubagent {
                native_agent_id: format!("cursor-subagent-{blk_key}"),
                tool_use_id: Some(blk_key.to_string()),
                title,
                agent_type: subagent_type,
                model,
                prompt,
                result: None,
                attachments: Vec::new(),
                status: ItemStatus::Completed,
                started_at: ts,
                completed_at: ts,
                child_session: None,
            })]
        }
        "SwitchMode" => {
            if let Some(target) = input.get("target_mode_id").and_then(Value::as_str) {
                if target.eq_ignore_ascii_case("plan") {
                    *interaction_mode = InteractionMode::Plan;
                } else {
                    *interaction_mode = InteractionMode::Default;
                }
            }
            vec![CanonicalItem::DynamicTool {
                native_key: blk_key.to_string(),
                tool_name: "SwitchMode".to_string(),
                input: input.clone(),
                output: None,
                attachments: Vec::new(),
                status: ItemStatus::Completed,
                started_at: ts,
                completed_at: ts,
            }]
        }
        "CallMcpTool" | "call_mcp_tool" => {
            let server = input
                .get("server")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let mcp_tool = input
                .get("toolName")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let resolved_name = match (server, mcp_tool) {
                (Some(s), Some(t)) => format!("mcp__{s}__{t}"),
                (None, Some(t)) => t.to_string(),
                _ => tool_name.to_string(),
            };
            let resolved_input = input
                .get("arguments")
                .filter(|v| !v.is_null())
                .cloned()
                .unwrap_or_else(|| input.clone());
            vec![CanonicalItem::DynamicTool {
                native_key: blk_key.to_string(),
                tool_name: resolved_name,
                input: resolved_input,
                output: None,
                attachments: Vec::new(),
                status: ItemStatus::Completed,
                started_at: ts,
                completed_at: ts,
            }]
        }
        "CallDynamicTool" => {
            let ns = input
                .get("namespace")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let dt_name = input
                .get("toolName")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let resolved_name = match (ns, dt_name) {
                (Some(n), Some(t)) => format!("{n}__{t}"),
                (None, Some(t)) => t.to_string(),
                _ => tool_name.to_string(),
            };
            let resolved_input = input
                .get("arguments")
                .filter(|v| !v.is_null())
                .cloned()
                .unwrap_or_else(|| input.clone());
            vec![CanonicalItem::DynamicTool {
                native_key: blk_key.to_string(),
                tool_name: resolved_name,
                input: resolved_input,
                output: None,
                attachments: Vec::new(),
                status: ItemStatus::Completed,
                started_at: ts,
                completed_at: ts,
            }]
        }
        _ => {
            vec![CanonicalItem::DynamicTool {
                native_key: blk_key.to_string(),
                tool_name: tool_name.to_string(),
                input: input.clone(),
                output: None,
                attachments: Vec::new(),
                status: ItemStatus::Completed,
                started_at: ts,
                completed_at: ts,
            }]
        }
    }
}

fn apply_tool_result(
    turns: &mut [CanonicalTurn],
    t_idx: usize,
    i_idx: usize,
    bobj: &serde_json::Map<String, Value>,
) {
    let is_error = bobj
        .get("is_error")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let content = bobj.get("content");
    let text_out = content.and_then(|c| match c {
        Value::String(s) => Some(s.clone()),
        Value::Array(arr) => {
            let parts: Vec<&str> = arr
                .iter()
                .filter_map(|item| item.get("text").and_then(Value::as_str))
                .collect();
            if parts.is_empty() {
                None
            } else {
                Some(parts.join("\n"))
            }
        }
        other => Some(other.to_string()),
    });
    let new_status = if is_error {
        ItemStatus::Failed
    } else {
        ItemStatus::Completed
    };

    let Some(item) = turns.get_mut(t_idx).and_then(|t| t.items.get_mut(i_idx)) else {
        return;
    };
    match item {
        CanonicalItem::CommandExecution { output, status, .. } => {
            if let Some(t) = text_out {
                *output = Some(t);
            }
            *status = new_status;
        }
        CanonicalItem::DynamicTool { output, status, .. }
        | CanonicalItem::WebSearch { output, status, .. } => {
            if let Some(t) = text_out {
                *output = Some(Value::String(t));
            }
            *status = new_status;
        }
        CanonicalItem::FileChange { status, .. } => {
            *status = new_status;
        }
        CanonicalItem::Subagent(sa) => {
            if let Some(t) = text_out {
                sa.result = Some(t);
            }
            sa.status = new_status;
        }
        _ => {}
    }
}

fn parse_apply_patch_items(base_key: &str, patch: &str, ts: DateTime<Utc>) -> Vec<CanonicalItem> {
    let mut sections: Vec<(String, String, Vec<String>)> = Vec::new();
    let mut current: Option<(String, String, Vec<String>)> = None;

    for line in patch.lines() {
        if line.starts_with("*** Begin Patch") || line.starts_with("*** End Patch") {
            continue;
        }
        if let Some(p) = line.strip_prefix("*** Add File:") {
            if let Some(prev) = current.take() {
                sections.push(prev);
            }
            current = Some(("create".to_string(), p.trim().to_string(), Vec::new()));
        } else if let Some(p) = line.strip_prefix("*** Update File:") {
            if let Some(prev) = current.take() {
                sections.push(prev);
            }
            current = Some(("modify".to_string(), p.trim().to_string(), Vec::new()));
        } else if let Some(p) = line.strip_prefix("*** Delete File:") {
            if let Some(prev) = current.take() {
                sections.push(prev);
            }
            current = Some(("delete".to_string(), p.trim().to_string(), Vec::new()));
        } else if let Some((_, ref mut target_path, ref mut lines)) = current {
            if let Some(moved) = line.strip_prefix("*** Move to:") {
                *target_path = moved.trim().to_string();
            } else {
                lines.push(line.to_string());
            }
        }
    }
    if let Some(last) = current {
        sections.push(last);
    }

    if sections.is_empty() {
        return vec![CanonicalItem::FileChange {
            native_key: base_key.to_string(),
            file_name: "patch".to_string(),
            operation: "modify".to_string(),
            diff_str: patch.to_string(),
            status: ItemStatus::Completed,
            started_at: ts,
            completed_at: ts,
        }];
    }

    let total = sections.len();
    sections
        .into_iter()
        .enumerate()
        .map(|(idx, (op, path, lines))| {
            let key = if total == 1 {
                base_key.to_string()
            } else {
                format!("{base_key}:file:{idx}")
            };
            CanonicalItem::FileChange {
                native_key: key,
                file_name: path,
                operation: op,
                diff_str: lines.join("\n"),
                status: ItemStatus::Completed,
                started_at: ts,
                completed_at: ts,
            }
        })
        .collect()
}

fn build_unified_diff(file_name: &str, old_text: &str, new_text: &str) -> String {
    let diff = TextDiff::from_lines(old_text, new_text);
    let old_header = if old_text.is_empty() {
        "/dev/null".to_string()
    } else {
        format!("a/{file_name}")
    };
    let new_header = format!("b/{file_name}");
    diff.unified_diff()
        .context_radius(3)
        .header(&old_header, &new_header)
        .to_string()
}

fn normalize_todo_status(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "completed" | "done" => "completed",
        "in_progress" | "in-progress" | "running" => "in_progress",
        "cancelled" | "canceled" => "cancelled",
        _ => "pending",
    }
}

fn todo_signature(steps: &[TodoStep]) -> String {
    steps
        .iter()
        .map(|s| format!("{}|{}|{}", s.id, s.status, s.text))
        .collect::<Vec<_>>()
        .join("\n")
}

fn normalize_ask_questions(input: &Value) -> Value {
    let Some(qs) = input.get("questions").and_then(Value::as_array) else {
        return json!([]);
    };
    let mapped: Vec<Value> = qs
        .iter()
        .map(|q| {
            let question_text = q
                .get("prompt")
                .or_else(|| q.get("question"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let header = q
                .get("id")
                .or_else(|| q.get("header"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let multi_select = q
                .get("allow_multiple")
                .or_else(|| q.get("multiSelect"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let options: Vec<Value> = q
                .get("options")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .map(|opt| {
                            let label = opt.get("label").and_then(Value::as_str).unwrap_or("");
                            let desc = opt.get("description").and_then(Value::as_str).unwrap_or("");
                            json!({
                                "label": label,
                                "description": desc,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            json!({
                "question": question_text,
                "header": header,
                "options": options,
                "multiSelect": multi_select,
            })
        })
        .collect();
    Value::Array(mapped)
}

fn is_cancellation_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("aborted")
        || lower.contains("cancelled")
        || lower.contains("canceled")
        || lower.contains("new_message_submitted")
}

pub(crate) fn has_t3_origin_marker(text: &str) -> bool {
    text.contains("<t3_code_orchestration_instructions>")
        || text.contains("<t3_code_instructions>")
        || text.contains("Generate a title that will help the user recognize this T3 Code thread")
}

pub(crate) struct ExtractedUserQuery {
    pub(crate) text: String,
    pub(crate) is_system_bootstrap: bool,
    pub(crate) is_synthetic_continuation: bool,
}

pub(crate) fn extract_clean_user_query(raw: &str) -> ExtractedUserQuery {
    // 1. Prefer explicit `<user_query>...</user_query>` sections when present.
    let mut query_parts: Vec<String> = Vec::new();
    let mut rest = raw;
    while let Some(start) = rest.find("<user_query>") {
        let after = &rest[start + "<user_query>".len()..];
        if let Some(end) = after.find("</user_query>") {
            let inner = after[..end].trim();
            if !inner.is_empty() {
                query_parts.push(inner.to_string());
            }
            rest = &after[end + "</user_query>".len()..];
        } else {
            let inner = after.trim();
            if !inner.is_empty() {
                query_parts.push(inner.to_string());
            }
            break;
        }
    }

    if !query_parts.is_empty() {
        let joined = query_parts.join("\n\n");
        let is_cont = joined.starts_with("Your previous response was interrupted.");
        return ExtractedUserQuery {
            text: joined,
            is_system_bootstrap: false,
            is_synthetic_continuation: is_cont,
        };
    }

    // 2. No `<user_query>` tag: strip known Cursor wrapper tags and check for system bootstrap.
    let mut cleaned = raw.to_string();
    for tag in [
        "timestamp",
        "image_files",
        "uploaded_documents",
        "t3_code_orchestration_instructions",
        "t3_code_instructions",
        "available_subagent_types",
        "mcp_server_catalog",
        "mcp_meta_tool_servers",
        "dynamic_tool_catalog",
        "dynamic_tool_namespaces",
    ] {
        cleaned = strip_xml_tag_block(&cleaned, tag);
    }

    let lines: Vec<&str> = cleaned
        .lines()
        .map(str::trim_end)
        .filter(|l| l.trim() != "[Image]")
        .collect();
    let trimmed = lines.join("\n").trim().to_string();

    if trimmed.is_empty()
        || trimmed.starts_with("If the available MCP tools do not fully support what the user")
    {
        return ExtractedUserQuery {
            text: String::new(),
            is_system_bootstrap: true,
            is_synthetic_continuation: false,
        };
    }

    let is_cont = trimmed.starts_with("Your previous response was interrupted.");
    ExtractedUserQuery {
        text: trimmed,
        is_system_bootstrap: false,
        is_synthetic_continuation: is_cont,
    }
}

fn strip_xml_tag_block(input: &str, tag: &str) -> String {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find(&open) {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + open.len()..];
        if let Some(end) = after_open.find(&close) {
            rest = &after_open[end + close.len()..];
        } else {
            // Unclosed tag: drop rest of that block.
            return out;
        }
    }
    out.push_str(rest);
    out
}

pub(crate) fn extract_timestamp_tag(raw: &str) -> Option<DateTime<Utc>> {
    let mut last_ts = None;
    let mut rest = raw;
    while let Some(start) = rest.find("<timestamp>") {
        let after = &rest[start + "<timestamp>".len()..];
        let Some(end) = after.find("</timestamp>") else {
            break;
        };
        let inner = after[..end].trim();
        if let Some(dt) = parse_cursor_timestamp(inner) {
            last_ts = Some(dt);
        }
        rest = &after[end + "</timestamp>".len()..];
    }
    last_ts
}

/// Parses Cursor human-readable timestamps such as:
/// - `Friday, Dec 18, 2026, 2:28 PM (UTC+1)`
/// - `Wednesday, Dec 2, 2026, 10:11 AM (UTC+1)`
/// - `Monday, Aug 24, 2026, 10:22 PM (UTC+2)`
/// - `Tuesday, Jan 5, 2027, 12:05 AM (UTC-5)`
/// - `Sunday, Mar 1, 2026, 9:30 AM (UTC+5:30)`
/// - `2026-12-18T13:28:00Z` (RFC3339 fallback)
pub fn parse_cursor_timestamp(raw: &str) -> Option<DateTime<Utc>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc));
    }

    // Split optional trailing `(UTC+1)` / `(UTC-5:30)` / `(UTC)` timezone group.
    let (main_part, offset_secs) = if let Some(open_paren) = trimmed.rfind('(') {
        let inside = trimmed[open_paren + 1..]
            .trim()
            .trim_end_matches(')')
            .trim();
        let secs = parse_utc_offset_seconds(inside)?;
        (trimmed[..open_paren].trim(), secs)
    } else {
        (trimmed, 0)
    };

    // Strip optional leading weekday: `Friday, Dec 18, 2026, 2:28 PM`
    let tokens: Vec<&str> = main_part
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    // Expected shapes:
    // 4 parts: [Weekday, "Dec 18", "2026", "2:28 PM"]
    // 3 parts: ["Dec 18", "2026", "2:28 PM"]
    let (month_day, year_str, time_str) = match tokens.as_slice() {
        [_, md, yr, tm] => (*md, *yr, *tm),
        [md, yr, tm] => (*md, *yr, *tm),
        _ => return None,
    };

    let mut md_parts = month_day.split_whitespace();
    let month_str = md_parts.next()?;
    let day_str = md_parts.next()?;
    let month = parse_english_month(month_str)?;
    let day: u32 = day_str.parse().ok()?;
    let year: i32 = year_str.parse().ok()?;

    let mut time_parts = time_str.split_whitespace();
    let hm_str = time_parts.next()?;
    let ampm = time_parts.next();
    let mut hm_split = hm_str.split(':');
    let mut hour: u32 = hm_split.next()?.parse().ok()?;
    let minute: u32 = hm_split.next()?.parse().ok()?;
    let second: u32 = hm_split.next().and_then(|s| s.parse().ok()).unwrap_or(0);

    if let Some(meridiem) = ampm {
        if meridiem.eq_ignore_ascii_case("AM") {
            if hour == 12 {
                hour = 0;
            }
        } else if meridiem.eq_ignore_ascii_case("PM") {
            if hour < 12 {
                hour += 12;
            }
        } else {
            return None;
        }
    }

    let date = NaiveDate::from_ymd_opt(year, month, day)?;
    let time = NaiveTime::from_hms_opt(hour, minute, second)?;
    let naive = NaiveDateTime::new(date, time);
    let offset = FixedOffset::east_opt(offset_secs)?;
    let local_dt = offset.from_local_datetime(&naive).single()?;
    Some(local_dt.with_timezone(&Utc))
}

fn parse_utc_offset_seconds(raw: &str) -> Option<i32> {
    let s = raw.trim();
    let rest = s
        .strip_prefix("UTC")
        .or_else(|| s.strip_prefix("GMT"))
        .or_else(|| s.strip_prefix("utc"))
        .or_else(|| s.strip_prefix("gmt"))?;
    let rest = rest.trim();
    if rest.is_empty() || rest == "Z" {
        return Some(0);
    }
    let (sign, digits) = if let Some(r) = rest.strip_prefix('+') {
        (1i32, r)
    } else if let Some(r) = rest.strip_prefix('-') {
        (-1i32, r)
    } else {
        let r = rest.strip_prefix('\u{2212}')?;
        (-1i32, r)
    };
    let (h, m) = if let Some((hs, ms)) = digits.split_once(':') {
        (hs.parse::<i32>().ok()?, ms.parse::<i32>().ok()?)
    } else {
        (digits.parse::<i32>().ok()?, 0i32)
    };
    if h > 14 || m >= 60 {
        return None;
    }
    Some(sign * (h * 3600 + m * 60))
}

fn parse_english_month(raw: &str) -> Option<u32> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "jan" | "january" => Some(1),
        "feb" | "february" => Some(2),
        "mar" | "march" => Some(3),
        "apr" | "april" => Some(4),
        "may" => Some(5),
        "jun" | "june" => Some(6),
        "jul" | "july" => Some(7),
        "aug" | "august" => Some(8),
        "sep" | "sept" | "september" => Some(9),
        "oct" | "october" => Some(10),
        "nov" | "november" => Some(11),
        "dec" | "december" => Some(12),
        _ => None,
    }
}

fn extract_image_file_paths(raw: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut rest = raw;
    while let Some(start) = rest.find("<image_files>") {
        let after = &rest[start + "<image_files>".len()..];
        let Some(end) = after.find("</image_files>") else {
            break;
        };
        let block = &after[..end];
        for line in block.lines() {
            let trimmed = line.trim();
            let candidate = trimmed
                .split_once(". ")
                .and_then(|(num, p)| num.chars().all(|c| c.is_ascii_digit()).then_some(p.trim()))
                .or_else(|| trimmed.strip_prefix("- ").map(str::trim));
            if let Some(p) = candidate
                && p.starts_with('/')
                && !p.is_empty()
            {
                out.push(PathBuf::from(p));
            }
        }
        rest = &after[end + "</image_files>".len()..];
    }
    out
}

fn extract_uploaded_doc_paths(raw: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut rest = raw;
    while let Some(start) = rest.find("<uploaded_documents>") {
        let after = &rest[start + "<uploaded_documents>".len()..];
        let Some(end) = after.find("</uploaded_documents>") else {
            break;
        };
        let block = &after[..end];
        for line in block.lines() {
            let trimmed = line.trim();
            let candidate = trimmed.strip_prefix("- ").map(str::trim).or_else(|| {
                trimmed.split_once(". ").and_then(|(num, p)| {
                    num.chars().all(|c| c.is_ascii_digit()).then_some(p.trim())
                })
            });
            if let Some(p) = candidate
                && p.starts_with('/')
                && !p.is_empty()
            {
                out.push(PathBuf::from(p));
            }
        }
        rest = &after[end + "</uploaded_documents>".len()..];
    }
    out
}

fn load_contained_image_attachments(
    paths: &[PathBuf],
    project_dir: Option<&Path>,
    line_num: usize,
    warnings: &mut Vec<String>,
) -> Vec<CanonicalAttachment> {
    let Some(pdir) = project_dir else {
        return Vec::new();
    };
    if !is_regular_non_symlink_dir(pdir) {
        return Vec::new();
    }
    let allowed_dirs = [pdir.join("assets"), pdir.join("attachments")];
    let owner_uid = expected_owner_uid(pdir);

    let mut out = Vec::new();
    for (idx, candidate) in paths.iter().enumerate() {
        if !candidate.is_absolute() || has_parent_dir_component(candidate) {
            continue;
        }
        let mut resolved = None;
        for root in &allowed_dirs {
            if let Some(c) =
                resolve_contained_regular_file_anchored(Some(pdir), candidate, root, owner_uid)
            {
                resolved = Some(c);
                break;
            }
        }
        let Some(canon) = resolved else {
            warnings.push(format!(
                "refused outside or unsafe Cursor image attachment {}",
                candidate.display()
            ));
            continue;
        };
        let Ok(bytes) = read_bounded_bytes(&canon, MAX_IMAGE_ATTACHMENT_BYTES) else {
            warnings.push(format!(
                "skipped unreadable or oversized Cursor image attachment {}",
                canon.display()
            ));
            continue;
        };
        if bytes.is_empty() {
            continue;
        }
        let name = canon
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image.png")
            .to_string();
        let mime_type = infer_image_mime(&name).to_string();
        let sha256 = sha256_bytes(&bytes);
        out.push(CanonicalAttachment {
            slot_key: format!("cursor:line:{line_num}:img:{idx}"),
            kind: AttachmentKind::Image,
            name,
            mime_type,
            bytes,
            sha256,
        });
    }
    out
}

fn infer_image_mime(file_name: &str) -> &'static str {
    let ext = file_name
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "svg" => "image/svg+xml",
        _ => "image/png",
    }
}

fn collect_paths_from_tool_input(
    tool_name: &str,
    input: &Value,
    observed_paths: &mut Vec<PathBuf>,
    observed_set: &mut BTreeSet<PathBuf>,
    plan_paths: &mut BTreeSet<PathBuf>,
) {
    let mut record = |raw: &str| {
        let trimmed = raw.trim();
        if !trimmed.starts_with('/') || trimmed.contains('\0') {
            return;
        }
        let pb = PathBuf::from(trimmed);
        if has_parent_dir_component(&pb) {
            return;
        }
        if is_cursor_plan_path(trimmed) {
            plan_paths.insert(pb);
            return;
        }
        // Skip Cursor's own internal metadata dirs and ephemeral T3 helper temp dirs when
        // collecting workspace cwd hints.
        if trimmed.contains("/.cursor/") || trimmed.contains("t3-cursor-text-") {
            return;
        }
        if observed_paths.len() < 128 && observed_set.insert(pb.clone()) {
            observed_paths.push(pb);
        }
    };

    if tool_name == "ApplyPatch"
        && let Some(patch) = input.as_str()
    {
        for line in patch.lines() {
            for prefix in [
                "*** Update File:",
                "*** Add File:",
                "*** Delete File:",
                "*** Move to:",
            ] {
                if let Some(p) = line.strip_prefix(prefix) {
                    record(p);
                }
            }
        }
        return;
    }

    if let Some(obj) = input.as_object() {
        for key in ["working_directory", "target_directory", "path", "file_path"] {
            if let Some(s) = obj.get(key).and_then(Value::as_str) {
                record(s);
            }
        }
        if let Some(arr) = obj.get("paths").and_then(Value::as_array) {
            for v in arr {
                if let Some(s) = v.as_str() {
                    record(s);
                }
            }
        }
    }
}

fn is_cursor_plan_path(p: &str) -> bool {
    p.ends_with(".md")
        && (p.contains("/.cursor/plans/") || p.contains("/plans/") && p.ends_with(".plan.md"))
}

fn collect_plan_paths_from_text(text: &str, out: &mut BTreeSet<PathBuf>) {
    if !text.contains(".plan.md") && !text.contains("/plans/") {
        return;
    }
    for token in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '<' | '>' | ','
            )
    }) {
        let trimmed = token.trim_end_matches(['.', ':', ';']);
        if trimmed.starts_with('/') && is_cursor_plan_path(trimmed) {
            let pb = PathBuf::from(trimmed);
            if !has_parent_dir_component(&pb) {
                out.insert(pb);
            }
        }
    }
}

fn collect_pr_urls(text: &str, ts: DateTime<Utc>, out: &mut HashMap<String, PullRequestRef>) {
    const PREFIX: &str = "https://github.com/";
    let mut rest = text;
    while let Some(pos) = rest.find(PREFIX) {
        let candidate = &rest[pos..];
        let end = candidate
            .find(|c: char| {
                c.is_whitespace() || matches!(c, '"' | '\'' | '`' | ')' | ']' | '>' | ',' | ';')
            })
            .unwrap_or(candidate.len());
        let raw_url = candidate[..end].trim_end_matches('.');
        if let Some(after) = raw_url.strip_prefix(PREFIX) {
            let parts: Vec<&str> = after.split('/').collect();
            if parts.len() >= 4
                && parts[2] == "pull"
                && !parts[0].is_empty()
                && !parts[1].is_empty()
                && let Ok(num) = parts[3]
                    .split(['#', '?'])
                    .next()
                    .unwrap_or("")
                    .parse::<u64>()
                && num > 0
            {
                let repo = format!("{}/{}", parts[0], parts[1]);
                let canonical_url = format!("{PREFIX}{repo}/pull/{num}");
                out.entry(canonical_url.clone())
                    .or_insert_with(|| PullRequestRef {
                        number: num,
                        url: canonical_url,
                        repository: repo,
                        linked_at: ts,
                    });
            }
        }
        rest = &rest[pos + PREFIX.len()..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Datelike;
    use chrono::Timelike;

    #[test]
    fn parses_cursor_human_timestamps() {
        let dt = parse_cursor_timestamp("Friday, Dec 18, 2026, 2:28 PM (UTC+1)").unwrap();
        assert_eq!(dt.year(), 2026);
        assert_eq!(dt.month(), 12);
        assert_eq!(dt.day(), 18);
        assert_eq!(dt.hour(), 13);
        assert_eq!(dt.minute(), 28);

        let dt2 = parse_cursor_timestamp("Wednesday, Dec 2, 2026, 12:05 AM (UTC-5)").unwrap();
        assert_eq!(dt2.year(), 2026);
        assert_eq!(dt2.month(), 12);
        assert_eq!(dt2.day(), 2);
        assert_eq!(dt2.hour(), 5);
        assert_eq!(dt2.minute(), 5);

        let dt3 = parse_cursor_timestamp("Sunday, Mar 1, 2026, 12:30 PM (UTC+5:30)").unwrap();
        assert_eq!(dt3.hour(), 7);
        assert_eq!(dt3.minute(), 0);

        let dt4 = parse_cursor_timestamp("2026-12-18T13:28:00Z").unwrap();
        assert_eq!(dt4.hour(), 13);
    }

    #[test]
    fn extracts_user_query_and_skips_bootstrap_messages() {
        let q = extract_clean_user_query(
            "<timestamp>Monday, Aug 24, 2026, 10:22 PM (UTC+2)</timestamp>\n<user_query>\ncheck the stacktrace\n</user_query>",
        );
        assert!(!q.is_system_bootstrap);
        assert_eq!(q.text, "check the stacktrace");

        let boot = extract_clean_user_query(
            "<mcp_server_catalog>\nThese were the available MCP servers\n</mcp_server_catalog>",
        );
        assert!(boot.is_system_bootstrap);
        assert!(boot.text.is_empty());

        let cont = extract_clean_user_query(
            "Your previous response was interrupted. Continue from where you left off.",
        );
        assert!(!cont.is_system_bootstrap);
        assert!(cont.is_synthetic_continuation);
    }
}
