use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde_json::{Map, Value, json};
use similar::TextDiff;

use crate::antigravity::artifacts::{
    antigravity_max_context_tokens, hydrate_contained_spillover, is_real_antigravity_model,
    load_contained_media_attachments, normalize_antigravity_model_selection,
};
use crate::claude::jsonl::NoImportableTurnsError;
use crate::claude::path_guard::is_regular_non_symlink_file;
use crate::model::{
    CanonicalAttachment, CanonicalItem, CanonicalSubagent, CanonicalTurn, EntrypointKind,
    InteractionMode, ItemStatus, ModelSelection, PullRequestRef, TodoStep, TokenUsage,
};

#[derive(Debug, Clone)]
pub(crate) struct RawStep {
    pub step_index: u64,
    pub source: String,
    pub step_type: String,
    pub status: String,
    pub created_at: Option<DateTime<Utc>>,
    pub model: Option<String>,
    pub thinking: Option<String>,
    pub content: Option<String>,
    pub error: Option<String>,
    pub error_code: Option<String>,
    pub exit_code: Option<i64>,
    pub input_tokens: Option<u64>,
    pub cache_read_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub tool_calls: Vec<RawToolCall>,
    pub media: Vec<Value>,
    pub is_compact: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct RawToolCall {
    pub name: String,
    pub args: Map<String, Value>,
}

#[derive(Debug, Clone)]
pub(crate) struct ParsedAntigravityTranscript {
    pub turns: Vec<CanonicalTurn>,
    pub pull_requests: Vec<PullRequestRef>,
    pub latest_model: ModelSelection,
    pub latest_context_usage: Option<TokenUsage>,
    pub interaction_mode: InteractionMode,
    pub detected_entrypoint: EntrypointKind,
    pub inferred_cwd: Option<PathBuf>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub warnings: Vec<String>,
}

/// Parses an Antigravity `transcript_full.jsonl` (with optional live tail merge from sibling
/// `transcript.jsonl`), canonically sorting all steps by `step_index` so out-of-order flushed
/// tool results always pair 1-to-1 with their `PLANNER_RESPONSE.tool_calls`.
pub(crate) fn parse_antigravity_transcript(
    primary_path: &Path,
    sibling_compact_path: Option<&Path>,
    app_data_root: Option<&Path>,
    brain_dir: Option<&Path>,
    expected_uid: Option<u32>,
    fallback_time: DateTime<Utc>,
) -> Result<ParsedAntigravityTranscript> {
    let mut warnings = Vec::new();
    let mut steps_by_index: BTreeMap<u64, RawStep> = BTreeMap::new();

    let primary_is_compact = primary_path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == "transcript.jsonl");

    read_jsonl_steps_into(
        primary_path,
        primary_is_compact,
        &mut steps_by_index,
        &mut warnings,
        false,
    )?;

    if let Some(compact_path) = sibling_compact_path
        && compact_path != primary_path
        && is_regular_non_symlink_file(compact_path)
    {
        read_jsonl_steps_into(compact_path, true, &mut steps_by_index, &mut warnings, true)?;
    }

    let steps: Vec<RawStep> = steps_by_index.into_values().collect();
    if steps.is_empty() {
        return Err(NoImportableTurnsError(primary_path.to_path_buf()).into());
    }

    // Pre-index background task completion SYSTEM_MESSAGEs (`M1`) so `run_command` steps that
    // went async (`status: "RUNNING"`) resolve to their real completion status, exit code, and output!
    let task_completions = collect_task_completions(&steps, brain_dir, expected_uid, &mut warnings);
    let mut consumed_task_notice_steps: HashSet<u64> = HashSet::new();

    let mut turns: Vec<CanonicalTurn> = Vec::new();
    let mut pull_requests: Vec<PullRequestRef> = Vec::new();
    let mut seen_pr_urls: HashSet<String> = HashSet::new();
    let mut seen_subagent_ids: HashSet<String> = HashSet::new();
    let mut latest_model = normalize_antigravity_model_selection(None);
    let mut latest_context_usage: Option<TokenUsage> = None;
    let mut interaction_mode = InteractionMode::Default;
    let mut detected_entrypoint = EntrypointKind::Cli;
    let mut inferred_cwd: Option<PathBuf> = None;

    let mut first_ts: Option<DateTime<Utc>> = None;
    let mut last_ts: Option<DateTime<Utc>> = None;
    let mut current_turn: Option<TurnAcc> = None;

    let mut i = 0usize;
    while i < steps.len() {
        let step = &steps[i];
        let step_ts = step.created_at.unwrap_or(fallback_time);
        if first_ts.is_none() {
            first_ts = Some(step_ts);
        }
        last_ts = Some(last_ts.map_or(step_ts, |prev| prev.max(step_ts)));

        if step.step_type == "USER_INPUT" {
            let raw_content = step.content.as_deref().unwrap_or("");
            if has_t3_instructions_envelope(raw_content) {
                detected_entrypoint = EntrypointKind::T3Code;
            }
            let user_text = clean_user_input_text(raw_content);
            if user_text.starts_with("/plan ") || user_text == "/plan" {
                interaction_mode = InteractionMode::Plan;
            }
            let attachments = load_contained_media_attachments(
                &step.media,
                &format!("step:{}", step.step_index),
                app_data_root,
                brain_dir,
                expected_uid,
                &mut warnings,
            );
            collect_pr_links(&user_text, step_ts, &mut seen_pr_urls, &mut pull_requests);

            if !user_text.is_empty() || !attachments.is_empty() {
                if let Some(acc) = current_turn.take() {
                    turns.push(acc.finish(turns.len() as u32 + 1, &latest_model));
                }
                current_turn = Some(TurnAcc::new(
                    format!("step:{}", step.step_index),
                    format!("user:step:{}", step.step_index),
                    user_text,
                    attachments,
                    step_ts,
                    latest_model.clone(),
                ));
            }
            i += 1;
            continue;
        }

        if step.step_type == "SYSTEM_MESSAGE" {
            if consumed_task_notice_steps.contains(&step.step_index) {
                i += 1;
                continue;
            }
            let raw_content = step.content.as_deref().unwrap_or("");
            if i == 0
                && let Some((_sender, body)) = parse_system_message_envelope(raw_content)
            {
                let prompt = clean_user_input_text(&body);
                if !prompt.is_empty() {
                    current_turn = Some(TurnAcc::new(
                        format!("step:{}", step.step_index),
                        format!("sys:step:{}", step.step_index),
                        prompt,
                        Vec::new(),
                        step_ts,
                        latest_model.clone(),
                    ));
                }
                i += 1;
                continue;
            }

            push_mid_turn_system_message(
                step,
                step_ts,
                &latest_model,
                &mut current_turn,
                &consumed_task_notice_steps,
            );
            i += 1;
            continue;
        }

        if step.step_type == "CHECKPOINT" {
            let acc = current_turn.get_or_insert_with(|| {
                TurnAcc::new(
                    format!("step:{}", step.step_index),
                    format!("checkpoint:step:{}", step.step_index),
                    "[Context compaction]".to_string(),
                    Vec::new(),
                    step_ts,
                    latest_model.clone(),
                )
            });
            let before_tokens = step
                .input_tokens
                .unwrap_or(0)
                .saturating_add(step.cache_read_tokens.unwrap_or(0));
            let after_tokens = step.output_tokens;
            acc.completed_at = acc.completed_at.max(step_ts);
            acc.items.push(CanonicalItem::Compaction {
                native_key: format!("step:{}:compact", step.step_index),
                before_tokens: (before_tokens > 0).then_some(before_tokens),
                after_tokens,
                started_at: step_ts,
                completed_at: step_ts,
            });
            if let Some(summary) = step
                .content
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                acc.items.push(CanonicalItem::SystemNotice {
                    native_key: format!("step:{}:compact-summary", step.step_index),
                    title: "Compaction summary".to_string(),
                    message: summary.to_string(),
                    started_at: step_ts,
                    completed_at: step_ts,
                });
            }
            i += 1;
            continue;
        }

        if step.step_type == "PLANNER_RESPONSE" {
            let acc = current_turn.get_or_insert_with(|| {
                TurnAcc::new(
                    format!("step:{}", step.step_index),
                    format!("assistant-only:step:{}", step.step_index),
                    "[Continued session]".to_string(),
                    Vec::new(),
                    step_ts,
                    latest_model.clone(),
                )
            });

            if let Some(raw_m) = step
                .model
                .as_deref()
                .filter(|m| is_real_antigravity_model(m))
            {
                latest_model = normalize_antigravity_model_selection(Some(raw_m));
                acc.model_selection = latest_model.clone();
            }
            acc.last_assistant_key = Some(format!("step:{}", step.step_index));
            acc.completed_at = acc.completed_at.max(step_ts);

            // Token accounting: Antigravity's `input_tokens` is uncached and `cache_read_tokens` is cached.
            let in_tok = step.input_tokens.unwrap_or(0);
            let cache_tok = step.cache_read_tokens.unwrap_or(0);
            let out_tok = step.output_tokens.unwrap_or(0);
            if in_tok > 0 || cache_tok > 0 || out_tok > 0 {
                let model_slug = latest_model.model.clone();
                let max_ctx = antigravity_max_context_tokens(&model_slug);
                let call_usage = TokenUsage {
                    input_tokens: in_tok,
                    output_tokens: out_tok,
                    cached_input_tokens: cache_tok,
                    cache_creation_tokens: 0,
                    reasoning_tokens: 0,
                    max_context_tokens: max_ctx,
                    models: vec![model_slug.clone()],
                };
                acc.add_usage(&call_usage);
                acc.last_context_usage = Some(call_usage.clone());
                latest_context_usage = Some(call_usage);
            }

            if let Some(thinking) = step
                .thinking
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                acc.items.push(CanonicalItem::Reasoning {
                    native_key: format!("step:{}:thinking", step.step_index),
                    text: thinking.to_string(),
                    started_at: step_ts,
                    completed_at: step_ts,
                });
            }

            if let Some(text) = step
                .content
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                collect_pr_links(text, step_ts, &mut seen_pr_urls, &mut pull_requests);
                acc.items.push(CanonicalItem::AssistantMessage {
                    native_key: format!("step:{}:text", step.step_index),
                    text: text.to_string(),
                    attachments: Vec::new(),
                    started_at: step_ts,
                    completed_at: step_ts,
                });
            }

            // Pair `tool_calls[0..k]` with upcoming MODEL tool result steps (type-aware matching
            // that survives missing results and intervening SYSTEM_MESSAGE wakeups — M5).
            let mut scan_idx = i + 1;
            let mut result_candidates: Vec<&RawStep> = Vec::new();
            let mut deferred_system_msgs: Vec<&RawStep> = Vec::new();
            while scan_idx < steps.len() {
                let cand = &steps[scan_idx];
                if is_model_tool_result_step(cand) {
                    if result_candidates.len() >= step.tool_calls.len() {
                        break;
                    }
                    result_candidates.push(cand);
                    scan_idx += 1;
                } else if cand.step_type == "SYSTEM_MESSAGE" && !step.tool_calls.is_empty() {
                    if has_upcoming_tool_result(&steps[scan_idx + 1..]) {
                        deferred_system_msgs.push(cand);
                        scan_idx += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            let (paired_indices, used_results) =
                pair_tool_calls_to_results(&step.tool_calls, &result_candidates);

            for (tc_idx, tc) in step.tool_calls.iter().enumerate() {
                let paired_result = paired_indices[tc_idx].map(|r_idx| result_candidates[r_idx]);

                let decoded_args = decode_tool_args(&tc.args, step.is_compact);
                if inferred_cwd.is_none() {
                    inferred_cwd = infer_cwd_from_tool_args(&tc.name, &decoded_args);
                }

                let res_ts = paired_result
                    .and_then(|r| {
                        r.content
                            .as_deref()
                            .and_then(extract_completed_at_timestamp)
                            .or(r.created_at)
                    })
                    .unwrap_or(step_ts);
                let item_start = paired_result.and_then(|r| r.created_at).unwrap_or(step_ts);
                let mut item_end = res_ts.max(item_start);

                let item_key = match paired_result {
                    Some(r) => format!("step:{}:tool:{}", r.step_index, tc_idx),
                    None => format!("step:{}:tool:{}:unpaired", step.step_index, tc_idx),
                };

                let (mut clean_output, mut item_status, result_attachments) = match paired_result {
                    Some(res) => {
                        let stripped = strip_step_timestamps(res.content.as_deref().unwrap_or(""));
                        let hydrated = hydrate_contained_spillover(
                            &stripped,
                            brain_dir,
                            expected_uid,
                            &mut warnings,
                        );
                        collect_pr_links(
                            &hydrated,
                            item_end,
                            &mut seen_pr_urls,
                            &mut pull_requests,
                        );
                        let atts = load_contained_media_attachments(
                            &res.media,
                            &item_key,
                            app_data_root,
                            brain_dir,
                            expected_uid,
                            &mut warnings,
                        );
                        let effective_exit = res.exit_code.or_else(|| {
                            (tc.name == "run_command")
                                .then(|| extract_exit_code_from_text(&stripped))
                                .flatten()
                        });
                        let st =
                            map_tool_result_status(&res.status, &res.step_type, effective_exit);
                        ((!hydrated.trim().is_empty()).then_some(hydrated), st, atts)
                    }
                    None => (None, ItemStatus::Interrupted, Vec::new()),
                };

                // M1: Upgrade backgrounded `run_command` steps (`status == RUNNING` / `Interrupted`)
                // using their subsequent `Task id "..." finished/canceled` completion SYSTEM_MESSAGE!
                if tc.name == "run_command"
                    && item_status == ItemStatus::Interrupted
                    && let Some(ref out_text) = clean_output
                    && let Some(task_id) = extract_background_task_id(out_text)
                    && let Some(comp) = task_completions.get(&task_id)
                {
                    item_status = comp.status;
                    item_end = item_end.max(comp.completed_at);
                    consumed_task_notice_steps.insert(comp.source_step_index);
                    if !comp.output.trim().is_empty() {
                        clean_output = Some(comp.output.clone());
                    }
                }

                acc.completed_at = acc.completed_at.max(item_end);
                last_ts = Some(last_ts.map_or(item_end, |prev| prev.max(item_end)));

                if let Some(item) = map_tool_call_to_item(
                    &tc.name,
                    &decoded_args,
                    &item_key,
                    clean_output,
                    result_attachments,
                    item_status,
                    item_start,
                    item_end,
                    &mut interaction_mode,
                    &mut seen_subagent_ids,
                ) {
                    acc.items.push(item);
                }
            }

            // Preserve any scanned MODEL result steps that did not pair with a tool call so no
            // tool output is ever silently dropped (`M5` Blocker 1).
            for (r_idx, res) in result_candidates.iter().enumerate() {
                if used_results[r_idx] {
                    continue;
                }
                let res_ts = res
                    .content
                    .as_deref()
                    .and_then(extract_completed_at_timestamp)
                    .or(res.created_at)
                    .unwrap_or(step_ts);
                let item_start = res.created_at.unwrap_or(step_ts);
                let item_end = res_ts.max(item_start);
                let stripped = strip_step_timestamps(res.content.as_deref().unwrap_or(""));
                let hydrated =
                    hydrate_contained_spillover(&stripped, brain_dir, expected_uid, &mut warnings);
                let atts = load_contained_media_attachments(
                    &res.media,
                    &format!("step:{}", res.step_index),
                    app_data_root,
                    brain_dir,
                    expected_uid,
                    &mut warnings,
                );
                if !hydrated.trim().is_empty() || !atts.is_empty() {
                    let st = map_tool_result_status(&res.status, &res.step_type, res.exit_code);
                    acc.completed_at = acc.completed_at.max(item_end);
                    last_ts = Some(last_ts.map_or(item_end, |prev| prev.max(item_end)));
                    acc.items.push(CanonicalItem::DynamicTool {
                        native_key: format!("step:{}:orphan-tool", res.step_index),
                        tool_name: res.step_type.to_ascii_lowercase(),
                        input: json!({}),
                        output: (!hydrated.trim().is_empty()).then_some(Value::String(hydrated)),
                        attachments: atts,
                        status: st,
                        started_at: item_start,
                        completed_at: item_end,
                    });
                }
            }

            if let Some(err_msg) = step
                .error
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                acc.items.push(CanonicalItem::Error {
                    native_key: format!("step:{}:planner-error", step.step_index),
                    title: "Model error".to_string(),
                    message: err_msg.to_string(),
                    code: step
                        .error_code
                        .clone()
                        .unwrap_or_else(|| "antigravity_error".to_string()),
                    class: classify_antigravity_error(err_msg),
                    retryable: err_msg.to_ascii_lowercase().contains("quota")
                        || err_msg.to_ascii_lowercase().contains("429")
                        || err_msg.to_ascii_lowercase().contains("retry"),
                    started_at: step_ts,
                    completed_at: step_ts,
                });
            }

            for sys_step in deferred_system_msgs {
                let sys_ts = sys_step.created_at.unwrap_or(step_ts);
                push_mid_turn_system_message(
                    sys_step,
                    sys_ts,
                    &latest_model,
                    &mut current_turn,
                    &consumed_task_notice_steps,
                );
            }

            i = scan_idx;
            continue;
        }

        if step.step_type == "ERROR_MESSAGE" {
            let msg = step
                .error
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .or(step.content.as_deref())
                .map(strip_step_timestamps)
                .unwrap_or_else(|| "Antigravity step error".to_string());
            let trimmed = msg.trim();
            if !trimmed.is_empty() {
                let acc = current_turn.get_or_insert_with(|| {
                    TurnAcc::new(
                        format!("step:{}", step.step_index),
                        format!("err:step:{}", step.step_index),
                        "[Error turn]".to_string(),
                        Vec::new(),
                        step_ts,
                        latest_model.clone(),
                    )
                });
                acc.completed_at = acc.completed_at.max(step_ts);
                acc.items.push(CanonicalItem::Error {
                    native_key: format!("step:{}:error", step.step_index),
                    title: "Antigravity error".to_string(),
                    message: trimmed.to_string(),
                    code: step
                        .error_code
                        .clone()
                        .unwrap_or_else(|| "antigravity_step_error".to_string()),
                    class: classify_antigravity_error(trimmed),
                    retryable: trimmed.to_ascii_lowercase().contains("retries remaining")
                        || trimmed.to_ascii_lowercase().contains("429")
                        || trimmed.to_ascii_lowercase().contains("quota"),
                    started_at: step_ts,
                    completed_at: step_ts,
                });
            }
            i += 1;
            continue;
        }

        // Unpaired MODEL step (e.g. a trailing step from a truncated transcript): preserve it cleanly.
        if is_model_tool_result_step(step) {
            let stripped = strip_step_timestamps(step.content.as_deref().unwrap_or(""));
            let hydrated =
                hydrate_contained_spillover(&stripped, brain_dir, expected_uid, &mut warnings);
            let atts = load_contained_media_attachments(
                &step.media,
                &format!("step:{}", step.step_index),
                app_data_root,
                brain_dir,
                expected_uid,
                &mut warnings,
            );
            if !hydrated.trim().is_empty() || !atts.is_empty() {
                let acc = current_turn.get_or_insert_with(|| {
                    TurnAcc::new(
                        format!("step:{}", step.step_index),
                        format!("orphan:step:{}", step.step_index),
                        "[Continued session]".to_string(),
                        Vec::new(),
                        step_ts,
                        latest_model.clone(),
                    )
                });
                let st = map_tool_result_status(&step.status, &step.step_type, step.exit_code);
                acc.completed_at = acc.completed_at.max(step_ts);
                acc.items.push(CanonicalItem::DynamicTool {
                    native_key: format!("step:{}:orphan-tool", step.step_index),
                    tool_name: step.step_type.to_ascii_lowercase(),
                    input: json!({}),
                    output: (!hydrated.trim().is_empty()).then_some(Value::String(hydrated)),
                    attachments: atts,
                    status: st,
                    started_at: step_ts,
                    completed_at: step_ts,
                });
            }
        }
        i += 1;
    }

    if let Some(acc) = current_turn.take() {
        turns.push(acc.finish(turns.len() as u32 + 1, &latest_model));
    }

    if turns.is_empty() {
        return Err(NoImportableTurnsError(primary_path.to_path_buf()).into());
    }

    // Clamp non-final turns' `completed_at` so a late background command completion in an earlier
    // turn never creates overlapping run windows with subsequent turns.
    for idx in 0..turns.len().saturating_sub(1) {
        let next_start = turns[idx + 1].started_at;
        if turns[idx].completed_at > next_start && next_start >= turns[idx].started_at {
            turns[idx].completed_at = next_start;
        }
    }

    let created_at = first_ts.unwrap_or(fallback_time);
    let updated_at = last_ts.unwrap_or(created_at).max(created_at);

    Ok(ParsedAntigravityTranscript {
        turns,
        pull_requests,
        latest_model,
        latest_context_usage,
        interaction_mode,
        detected_entrypoint,
        inferred_cwd,
        created_at,
        updated_at,
        warnings,
    })
}

fn read_jsonl_steps_into(
    path: &Path,
    is_compact: bool,
    out: &mut BTreeMap<u64, RawStep>,
    warnings: &mut Vec<String>,
    merge_missing_or_upgraded_only: bool,
) -> Result<()> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut bad_lines = 0usize;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let Ok(raw_line) = line_res else {
            bad_lines += 1;
            continue;
        };
        let line = if line_idx == 0 {
            raw_line.strip_prefix('\u{FEFF}').unwrap_or(&raw_line)
        } else {
            &raw_line
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            bad_lines += 1;
            continue;
        };
        let Some(step) = parse_raw_step(&val, is_compact) else {
            bad_lines += 1;
            continue;
        };

        if merge_missing_or_upgraded_only {
            match out.get(&step.step_index) {
                None => {
                    out.insert(step.step_index, step);
                }
                Some(existing) if existing.status == "RUNNING" && step.status != "RUNNING" => {
                    out.insert(step.step_index, step);
                }
                Some(_) => {}
            }
        } else {
            out.insert(step.step_index, step);
        }
    }

    if bad_lines > 0 {
        warnings.push(format!(
            "skipped {bad_lines} malformed JSONL line(s) in {}",
            path.display()
        ));
    }
    Ok(())
}

fn parse_raw_step(val: &Value, is_compact: bool) -> Option<RawStep> {
    let obj = val.as_object()?;
    let step_index = obj.get("step_index").and_then(Value::as_u64)?;
    let source = obj
        .get("source")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let step_type = obj
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if step_type.is_empty() {
        return None;
    }
    let status = obj
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let created_at = obj
        .get("created_at")
        .and_then(Value::as_str)
        .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
        .map(|dt| dt.with_timezone(&Utc));

    let tool_calls = obj
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|tc| {
                    let tco = tc.as_object()?;
                    let name = tco.get("name").and_then(Value::as_str)?.to_string();
                    let args = tco
                        .get("args")
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default();
                    Some(RawToolCall { name, args })
                })
                .collect()
        })
        .unwrap_or_default();

    let media = obj
        .get("media")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    Some(RawStep {
        step_index,
        source,
        step_type,
        status,
        created_at,
        model: obj
            .get("model")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        thinking: obj
            .get("thinking")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        content: obj
            .get("content")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        error: obj
            .get("error")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        error_code: obj
            .get("error_code")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        exit_code: obj.get("exit_code").and_then(Value::as_i64),
        input_tokens: obj.get("input_tokens").and_then(Value::as_u64),
        cache_read_tokens: obj.get("cache_read_tokens").and_then(Value::as_u64),
        output_tokens: obj.get("output_tokens").and_then(Value::as_u64),
        tool_calls,
        media,
        is_compact,
    })
}

fn is_model_tool_result_step(step: &RawStep) -> bool {
    step.source == "MODEL"
        && step.step_type != "PLANNER_RESPONSE"
        && step.step_type != "USER_INPUT"
        && step.step_type != "SYSTEM_MESSAGE"
        && step.step_type != "CHECKPOINT"
}

fn decode_tool_args(args: &Map<String, Value>, is_compact: bool) -> Map<String, Value> {
    if !is_compact {
        return args.clone();
    }
    let mut out = Map::with_capacity(args.len());
    for (k, v) in args {
        let decoded = match v {
            Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| v.clone()),
            other => other.clone(),
        };
        out.insert(k.clone(), decoded);
    }
    out
}

fn map_tool_result_status(status: &str, step_type: &str, exit_code: Option<i64>) -> ItemStatus {
    let upper = status.trim().to_ascii_uppercase();
    if step_type == "ERROR_MESSAGE" || matches!(upper.as_str(), "ERROR" | "INVALID" | "FAILED") {
        return ItemStatus::Failed;
    }
    if let Some(code) = exit_code
        && code != 0
    {
        return ItemStatus::Failed;
    }
    match upper.as_str() {
        "DONE" | "COMPLETED" => ItemStatus::Completed,
        _ => ItemStatus::Interrupted,
    }
}

#[allow(clippy::too_many_arguments)]
fn map_tool_call_to_item(
    tool_name: &str,
    args: &Map<String, Value>,
    item_key: &str,
    output: Option<String>,
    attachments: Vec<CanonicalAttachment>,
    status: ItemStatus,
    started_at: DateTime<Utc>,
    completed_at: DateTime<Utc>,
    interaction_mode: &mut InteractionMode,
    seen_subagent_ids: &mut HashSet<String>,
) -> Option<CanonicalItem> {
    match tool_name {
        "run_command" => {
            let command = get_str_arg(args, &["CommandLine", "command", "Command"])
                .unwrap_or_default()
                .to_string();
            let description =
                get_str_arg(args, &["toolSummary", "Description"]).map(ToOwned::to_owned);
            Some(CanonicalItem::CommandExecution {
                native_key: item_key.to_string(),
                command,
                description,
                output,
                attachments,
                status,
                started_at,
                completed_at,
            })
        }
        "edit_file" | "replace_file_content" | "multi_replace_file_content" => {
            let file_name = get_str_arg(args, &["Path", "TargetFile", "path"])
                .unwrap_or("unknown")
                .to_string();
            let mut diff_str = synthesize_edit_diff(args);
            if status == ItemStatus::Failed
                && let Some(ref err_out) = output
                && !err_out.trim().is_empty()
            {
                if !diff_str.is_empty() {
                    diff_str.push('\n');
                }
                diff_str.push_str("# Error: ");
                diff_str.push_str(err_out.trim());
            }
            Some(CanonicalItem::FileChange {
                native_key: item_key.to_string(),
                file_name,
                operation: "edit".to_string(),
                diff_str,
                status,
                started_at,
                completed_at,
            })
        }
        "write_file" | "write_to_file" => {
            let file_name = get_str_arg(args, &["Path", "TargetFile", "path"])
                .unwrap_or("unknown")
                .to_string();
            let content = get_str_arg(args, &["Content", "CodeContent"]).unwrap_or("");
            let is_append = args.get("Append").and_then(Value::as_bool).unwrap_or(false);
            let is_overwrite = args
                .get("Overwrite")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let operation = if is_append || is_overwrite {
                "edit"
            } else {
                "create"
            };
            let mut diff_str = synthesize_create_diff(&file_name, content);
            if status == ItemStatus::Failed
                && let Some(ref err_out) = output
                && !err_out.trim().is_empty()
            {
                if !diff_str.is_empty() {
                    diff_str.push('\n');
                }
                diff_str.push_str("# Error: ");
                diff_str.push_str(err_out.trim());
            }
            Some(CanonicalItem::FileChange {
                native_key: item_key.to_string(),
                file_name,
                operation: operation.to_string(),
                diff_str,
                status,
                started_at,
                completed_at,
            })
        }
        "update_steps" => {
            let steps: Vec<TodoStep> = args
                .get("steps")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .enumerate()
                        .filter_map(|(idx, s)| {
                            let obj = s.as_object()?;
                            let title = obj.get("title").and_then(Value::as_str)?.trim();
                            if title.is_empty() {
                                return None;
                            }
                            let raw_st = obj
                                .get("status")
                                .and_then(Value::as_str)
                                .unwrap_or("pending");
                            let mapped_st = match raw_st {
                                "done" | "completed" => "completed",
                                "in_progress" => "in_progress",
                                _ => "pending",
                            };
                            Some(TodoStep {
                                id: format!("step-{}", idx + 1),
                                text: title.to_string(),
                                status: mapped_st.to_string(),
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            if steps.is_empty() {
                None
            } else {
                Some(CanonicalItem::TodoList {
                    native_key: item_key.to_string(),
                    steps,
                    started_at,
                    completed_at,
                })
            }
        }
        "task_boundary" => {
            let task_name = get_str_arg(args, &["TaskName"]).unwrap_or("").trim();
            let task_status = get_str_arg(args, &["TaskStatus"]).unwrap_or("").trim();
            let mode = get_str_arg(args, &["Mode"]).unwrap_or("").trim();
            let text = if !task_name.is_empty() && !task_status.is_empty() {
                format!("{task_name}: {task_status}")
            } else if !task_name.is_empty() {
                task_name.to_string()
            } else if !task_status.is_empty() {
                task_status.to_string()
            } else {
                return None;
            };
            let st = if mode.eq_ignore_ascii_case("PLANNING") {
                *interaction_mode = InteractionMode::Plan;
                "in_progress"
            } else {
                "in_progress"
            };
            Some(CanonicalItem::TodoList {
                native_key: item_key.to_string(),
                steps: vec![TodoStep {
                    id: "step-1".to_string(),
                    text,
                    status: st.to_string(),
                }],
                started_at,
                completed_at,
            })
        }
        "exit_plan_mode" => {
            let markdown = get_str_arg(args, &["plan", "Plan", "markdown"])
                .unwrap_or("")
                .trim();
            if markdown.is_empty() {
                None
            } else {
                Some(CanonicalItem::ProposedPlan {
                    native_key: item_key.to_string(),
                    markdown: markdown.to_string(),
                    started_at,
                    completed_at,
                })
            }
        }
        "enter_plan_mode" => {
            *interaction_mode = InteractionMode::Plan;
            Some(CanonicalItem::DynamicTool {
                native_key: item_key.to_string(),
                tool_name: tool_name.to_string(),
                input: Value::Object(args.clone()),
                output: output.map(Value::String),
                attachments,
                status,
                started_at,
                completed_at,
            })
        }
        "ask_question" => {
            let questions = normalize_ask_question_input(args);
            let answer = output.as_deref().and_then(parse_ask_question_answers);
            Some(CanonicalItem::UserInputRequest {
                native_key: item_key.to_string(),
                questions,
                answer,
                started_at,
                completed_at,
            })
        }
        "search_web" => Some(CanonicalItem::WebSearch {
            native_key: item_key.to_string(),
            tool_name: tool_name.to_string(),
            input: Value::Object(args.clone()),
            output: output.map(Value::String),
            attachments,
            status,
            started_at,
            completed_at,
        }),
        "invoke_subagent" => {
            let role = get_str_arg(args, &["Role", "role"])
                .unwrap_or("Subagent")
                .to_string();
            let type_name = get_str_arg(args, &["TypeName", "typeName"]).map(ToOwned::to_owned);
            let prompt = get_str_arg(args, &["Prompt", "prompt"])
                .unwrap_or("")
                .to_string();
            let model = get_str_arg(args, &["Model", "model"])
                .filter(|m| !m.eq_ignore_ascii_case("inherit") && is_real_antigravity_model(m))
                .map(|m| normalize_antigravity_model_selection(Some(m)).model);

            if let Some(child_id) = output.as_deref().and_then(extract_subagent_conversation_id)
                && seen_subagent_ids.insert(child_id.clone())
            {
                Some(CanonicalItem::Subagent(CanonicalSubagent {
                    native_agent_id: child_id,
                    tool_use_id: Some(item_key.to_string()),
                    title: role,
                    agent_type: type_name,
                    model,
                    prompt,
                    result: output,
                    attachments,
                    status,
                    started_at,
                    completed_at,
                    child_session: None,
                }))
            } else {
                Some(CanonicalItem::DynamicTool {
                    native_key: item_key.to_string(),
                    tool_name: tool_name.to_string(),
                    input: Value::Object(args.clone()),
                    output: output.map(Value::String),
                    attachments,
                    status,
                    started_at,
                    completed_at,
                })
            }
        }
        "call_mcp_tool" => {
            let server = get_str_arg(args, &["ServerName"]).unwrap_or("mcp");
            let tool = get_str_arg(args, &["ToolName"]).unwrap_or("tool");
            let mcp_name = format!("mcp__{server}__{tool}");
            let input = args
                .get("Arguments")
                .cloned()
                .unwrap_or_else(|| Value::Object(args.clone()));
            Some(CanonicalItem::DynamicTool {
                native_key: item_key.to_string(),
                tool_name: mcp_name,
                input,
                output: output.map(Value::String),
                attachments,
                status,
                started_at,
                completed_at,
            })
        }
        _ => Some(CanonicalItem::DynamicTool {
            native_key: item_key.to_string(),
            tool_name: tool_name.to_string(),
            input: Value::Object(args.clone()),
            output: output.map(Value::String),
            attachments,
            status,
            started_at,
            completed_at,
        }),
    }
}

fn get_str_arg<'a>(args: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
    for k in keys {
        if let Some(s) = args.get(*k).and_then(Value::as_str) {
            return Some(s);
        }
    }
    None
}

fn synthesize_edit_diff(args: &Map<String, Value>) -> String {
    let mut parts = Vec::new();
    if let (Some(old), Some(new)) = (
        get_str_arg(args, &["Target", "TargetContent"]),
        get_str_arg(args, &["Replacement", "ReplacementContent"]),
    ) {
        parts.push(unified_diff_between(old, new));
    }
    if let Some(edits) = args
        .get("Edits")
        .or_else(|| args.get("ReplacementChunks"))
        .and_then(Value::as_array)
    {
        for edit in edits {
            if let Some(eo) = edit.as_object() {
                let old = get_str_arg(eo, &["Target", "TargetContent"]).unwrap_or("");
                let new = get_str_arg(eo, &["Replacement", "ReplacementContent"]).unwrap_or("");
                if !old.is_empty() || !new.is_empty() {
                    parts.push(unified_diff_between(old, new));
                }
            }
        }
    }
    parts.join("\n")
}

fn unified_diff_between(old: &str, new: &str) -> String {
    let diff = TextDiff::from_lines(old, new);
    diff.unified_diff().context_radius(2).to_string()
}

fn synthesize_create_diff(path: &str, content: &str) -> String {
    let mut out = format!("--- /dev/null\n+++ b/{path}\n");
    let lines: Vec<&str> = content.lines().collect();
    out.push_str(&format!("@@ -0,0 +1,{} @@\n", lines.len()));
    for line in lines {
        out.push('+');
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn normalize_ask_question_input(args: &Map<String, Value>) -> Value {
    let Some(qs) = args.get("questions").and_then(Value::as_array) else {
        return json!([]);
    };
    let normalized: Vec<Value> = qs
        .iter()
        .enumerate()
        .filter_map(|(idx, q)| {
            let qo = q.as_object()?;
            let question = qo.get("question").and_then(Value::as_str)?.trim();
            let options: Vec<Value> = qo
                .get("options")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|o| match o {
                            Value::String(s) => Some(json!({ "label": s, "description": "" })),
                            Value::Object(oo) => {
                                let lbl = oo.get("label").and_then(Value::as_str)?;
                                let desc =
                                    oo.get("description").and_then(Value::as_str).unwrap_or("");
                                Some(json!({ "label": lbl, "description": desc }))
                            }
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default();
            Some(json!({
                "id": format!("q{}", idx + 1),
                "header": format!("Q{}", idx + 1),
                "question": question,
                "multiSelect": qo.get("is_multi_select").and_then(Value::as_bool).unwrap_or(false),
                "options": options,
            }))
        })
        .collect();
    Value::Array(normalized)
}

fn parse_ask_question_answers(raw: &str) -> Option<Value> {
    let mut answers = Map::new();
    let mut cur_id: Option<String> = None;
    let mut cur_val = String::new();

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix('A')
            && let Some((digits, val)) = rest.split_once(':')
            && !digits.is_empty()
            && digits.chars().all(|c| c.is_ascii_digit())
        {
            if let Some(prev_id) = cur_id.take() {
                answers.insert(prev_id, Value::String(cur_val.trim().to_string()));
            }
            cur_id = Some(format!("q{digits}"));
            cur_val = val.trim().to_string();
        } else if cur_id.is_some() {
            if !cur_val.is_empty() {
                cur_val.push('\n');
            }
            cur_val.push_str(line);
        }
    }
    if let Some(prev_id) = cur_id.take() {
        answers.insert(prev_id, Value::String(cur_val.trim().to_string()));
    }
    if answers.is_empty() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(json!({ "answers": { "q1": trimmed } }))
        }
    } else {
        Some(json!({ "answers": Value::Object(answers) }))
    }
}

pub(crate) fn extract_subagent_conversation_id(raw: &str) -> Option<String> {
    if let Some(start) = raw.find('{')
        && let Some(end) = raw.rfind('}')
        && end > start
        && let Ok(val) = serde_json::from_str::<Value>(&raw[start..=end])
        && let Some(cid) = val.get("conversationId").and_then(Value::as_str)
        && !cid.trim().is_empty()
    {
        return Some(cid.trim().to_string());
    }
    None
}

fn infer_cwd_from_tool_args(tool_name: &str, args: &Map<String, Value>) -> Option<PathBuf> {
    if matches!(
        tool_name,
        "read_file"
            | "view_file"
            | "edit_file"
            | "write_file"
            | "write_to_file"
            | "replace_file_content"
            | "multi_replace_file_content"
    ) && let Some(p) = get_str_arg(args, &["Path", "TargetFile", "AbsolutePath"])
    {
        let pb = PathBuf::from(p);
        if pb.is_absolute()
            && !p.contains("/.gemini/")
            && !p.contains("/.t3/userdata/")
            && !p.contains("/.agents/")
            && let Some(parent) = pb.parent()
            && parent.is_dir()
        {
            let home = dirs::home_dir();
            let mut cur = Some(parent);
            while let Some(dir) = cur {
                if home.as_deref() == Some(dir) || dir.parent().is_none() {
                    break;
                }
                if dir.join(".git").exists() {
                    return Some(dir.to_path_buf());
                }
                cur = dir.parent();
            }
            return Some(parent.to_path_buf());
        }
    }
    None
}

pub(crate) fn has_t3_instructions_envelope(raw: &str) -> bool {
    raw.contains("<t3_code_instructions>\n## T3 Code")
        || raw.contains("<t3_code_instructions>\r\n## T3 Code")
}

pub(crate) fn clean_user_input_text(raw: &str) -> String {
    let mut text = raw.trim().to_string();

    // Unwrap outer `<USER_REQUEST>...</USER_REQUEST>` if present.
    if let Some(inner) = extract_tag_inner(&text, "USER_REQUEST") {
        text = inner.trim().to_string();
    }
    // Strip trailing wrapper tags that Antigravity appends after `<USER_REQUEST>`.
    for tag in [
        "ADDITIONAL_METADATA",
        "USER_SETTINGS_CHANGE",
        "runtime_info",
    ] {
        text = strip_tag_block(&text, tag);
    }
    // If T3 Code wrapped the real user prompt inside `<user_request>...</user_request>` alongside
    // `<t3_code_instructions>...</t3_code_instructions>`, extract the clean prompt!
    if has_t3_instructions_envelope(&text) {
        if let Some(inner) = extract_tag_inner(&text, "user_request") {
            return inner.trim().to_string();
        }
        text = strip_tag_block(&text, "t3_code_instructions");
    } else if let Some(inner) = extract_tag_inner(&text, "user_request")
        && text.starts_with("<user_request>")
    {
        return inner.trim().to_string();
    }
    text.trim().to_string()
}

fn extract_tag_inner<'a>(input: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = input.find(&open)? + open.len();
    let end = input[start..].rfind(&close)? + start;
    Some(&input[start..end])
}

fn strip_tag_block(input: &str, tag: &str) -> String {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let mut out = input.to_string();
    while let Some(s) = out.find(&open) {
        if let Some(rel_e) = out[s + open.len()..].find(&close) {
            let e = s + open.len() + rel_e + close.len();
            out.replace_range(s..e, "");
        } else {
            break;
        }
    }
    out
}

pub(crate) fn parse_system_message_envelope(raw: &str) -> Option<(String, String)> {
    // H1: Real Antigravity SYSTEM_MESSAGE records start with:
    //   "The following is a <SYSTEM_MESSAGE> not actually sent by the user...\n\n<SYSTEM_MESSAGE>\n[Message] ..."
    // Scan every `<SYSTEM_MESSAGE>` occurrence and pick the one whose inner content starts with `[Message]`.
    let open = "<SYSTEM_MESSAGE>";
    let close = "</SYSTEM_MESSAGE>";
    let mut search_from = 0usize;
    let mut matched_inner: Option<&str> = None;

    while let Some(rel) = raw[search_from..].find(open) {
        let start = search_from + rel + open.len();
        let slice = &raw[start..];
        let trimmed = slice.trim_start();
        if trimmed.starts_with("[Message]") {
            let inner = match slice.rfind(close) {
                Some(end) => &slice[..end],
                None => slice,
            };
            matched_inner = Some(inner.trim());
            break;
        }
        search_from = start;
    }

    let inner = matched_inner.or_else(|| {
        let trimmed = raw.trim();
        trimmed.starts_with("[Message]").then_some(trimmed)
    })?;
    let rest = inner.strip_prefix("[Message]")?.trim();
    let content_idx = rest.find(" content=")?;
    let header = &rest[..content_idx];
    let body = &rest[content_idx + " content=".len()..];
    let sender = header
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("sender="))
        .unwrap_or("system")
        .to_string();
    Some((sender, body.trim().to_string()))
}

struct TaskCompletion {
    source_step_index: u64,
    status: ItemStatus,
    completed_at: DateTime<Utc>,
    output: String,
}

fn collect_task_completions(
    steps: &[RawStep],
    brain_dir: Option<&Path>,
    expected_uid: Option<u32>,
    warnings: &mut Vec<String>,
) -> HashMap<String, TaskCompletion> {
    let mut out = HashMap::new();
    for step in steps {
        if step.step_type != "SYSTEM_MESSAGE" {
            continue;
        }
        let Some(raw) = step.content.as_deref() else {
            continue;
        };
        let Some((sender, body)) = parse_system_message_envelope(raw) else {
            continue;
        };
        let task_id = if sender.contains("/task-") {
            sender.clone()
        } else if let Some(tid) = extract_task_id_from_completion_body(&body) {
            tid
        } else {
            continue;
        };

        let header_lower = body.lines().next().unwrap_or("").to_ascii_lowercase();
        let exit_code = extract_exit_code_from_text(&body);
        let status = if let Some(code) = exit_code {
            if code == 0 {
                ItemStatus::Completed
            } else {
                ItemStatus::Failed
            }
        } else if header_lower.contains("was canceled") || header_lower.contains("was cancelled") {
            ItemStatus::Interrupted
        } else if header_lower.contains("failed") || header_lower.contains("error") {
            ItemStatus::Failed
        } else if header_lower.contains("finished with result") {
            ItemStatus::Completed
        } else {
            continue;
        };

        let hydrated = hydrate_contained_spillover(&body, brain_dir, expected_uid, warnings);
        let completed_at = step.created_at.unwrap_or(DateTime::<Utc>::UNIX_EPOCH);
        out.insert(
            task_id,
            TaskCompletion {
                source_step_index: step.step_index,
                status,
                completed_at,
                output: hydrated,
            },
        );
    }
    out
}

fn extract_background_task_id(text: &str) -> Option<String> {
    for line in text.lines().take(6) {
        if let Some(pos) = line.find("task id:") {
            let tid = line[pos + "task id:".len()..]
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_matches(['"', '\'', '.', ',']);
            if !tid.is_empty() {
                return Some(tid.to_string());
            }
        }
    }
    None
}

fn extract_task_id_from_completion_body(body: &str) -> Option<String> {
    let rest = body.trim().strip_prefix("Task id \"")?;
    let end = rest.find('"')?;
    let tid = &rest[..end];
    (!tid.is_empty()).then(|| tid.to_string())
}

fn extract_exit_code_from_text(text: &str) -> Option<i64> {
    for line in text.lines().take(12) {
        let trimmed = line.trim();
        let rest = trimmed
            .strip_prefix("Command exited with code ")
            .or_else(|| trimmed.strip_prefix("The command exited with code "));
        if let Some(rest) = rest {
            let num_str = rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_end_matches('.');
            if let Ok(code) = num_str.parse::<i64>() {
                return Some(code);
            }
        }
    }
    None
}

fn has_upcoming_tool_result(slice: &[RawStep]) -> bool {
    for st in slice {
        if is_model_tool_result_step(st) {
            return true;
        }
        if st.step_type != "SYSTEM_MESSAGE" {
            return false;
        }
    }
    false
}

fn step_type_compatible_with_tool(step_type: &str, tool_name: &str) -> bool {
    match step_type {
        "RUN_COMMAND" => tool_name == "run_command",
        "VIEW_FILE" => matches!(
            tool_name,
            "view_file" | "read_file" | "view_file_outline" | "view_code_item"
        ),
        "LIST_DIRECTORY" => matches!(tool_name, "list_dir" | "find_by_name"),
        "GREP_SEARCH" => tool_name == "grep_search",
        "FIND_BY_NAME" => tool_name == "find_by_name",
        "CODE_ACTION" => matches!(
            tool_name,
            "write_file"
                | "write_to_file"
                | "edit_file"
                | "replace_file_content"
                | "multi_replace_file_content"
        ),
        _ => true,
    }
}

fn is_typed_result_step(step_type: &str) -> bool {
    matches!(
        step_type,
        "RUN_COMMAND"
            | "VIEW_FILE"
            | "CODE_ACTION"
            | "LIST_DIRECTORY"
            | "GREP_SEARCH"
            | "FIND_BY_NAME"
    )
}

/// Pairs `tool_calls` to `results` in order while guaranteeing:
/// 1. Every result is assigned to AT MOST ONE tool call (never duplicated).
/// 2. Typed Gen-1 step kinds (`RUN_COMMAND`, `VIEW_FILE`, `CODE_ACTION`) prefer compatible calls
///    so a missing earlier result never shifts a `VIEW_FILE` result onto a `run_command` call.
/// 3. Unused results are returned via `used` so the caller preserves them as orphan items instead
///    of silently dropping them (`M5` Blocker 1).
fn pair_tool_calls_to_results(
    tool_calls: &[RawToolCall],
    results: &[&RawStep],
) -> (Vec<Option<usize>>, Vec<bool>) {
    let mut assignments = vec![None; tool_calls.len()];
    let mut used = vec![false; results.len()];

    for (tc_idx, tc) in tool_calls.iter().enumerate() {
        // Find the first unused result in order.
        let Some(first_unused) = (0..results.len()).find(|&idx| !used[idx]) else {
            break;
        };
        let res = results[first_unused];
        if step_type_compatible_with_tool(&res.step_type, &tc.name) {
            assignments[tc_idx] = Some(first_unused);
            used[first_unused] = true;
            continue;
        }

        // `res` is a typed step that doesn't match `tc`:
        // If a later tool call matches `res`, leave `res` for that later call and look ahead for
        // an unused result compatible with `tc` ONLY if it is also typed (avoiding stealing a
        // later generic result out of order).
        let later_call_matches_res = tool_calls[tc_idx + 1..]
            .iter()
            .any(|later| step_type_compatible_with_tool(&res.step_type, &later.name));
        if !later_call_matches_res {
            if let Some(compat_idx) = ((first_unused + 1)..results.len()).find(|&idx| {
                !used[idx] && step_type_compatible_with_tool(&results[idx].step_type, &tc.name)
            }) {
                assignments[tc_idx] = Some(compat_idx);
                used[compat_idx] = true;
            } else if !is_typed_result_step(&res.step_type) {
                assignments[tc_idx] = Some(first_unused);
                used[first_unused] = true;
            }
        }
    }

    (assignments, used)
}

fn push_mid_turn_system_message(
    step: &RawStep,
    step_ts: DateTime<Utc>,
    latest_model: &ModelSelection,
    current_turn: &mut Option<TurnAcc>,
    consumed_task_notice_steps: &HashSet<u64>,
) {
    if consumed_task_notice_steps.contains(&step.step_index) {
        return;
    }
    let raw_content = step.content.as_deref().unwrap_or("");
    let Some((sender, body)) = parse_system_message_envelope(raw_content) else {
        return;
    };
    let body_trimmed = body.trim();
    if body_trimmed.is_empty() || body_trimmed.starts_with("[Notice] All your subagents") {
        return;
    }
    let acc = current_turn.get_or_insert_with(|| {
        TurnAcc::new(
            format!("step:{}", step.step_index),
            format!("sys:step:{}", step.step_index),
            "[System message]".to_string(),
            Vec::new(),
            step_ts,
            latest_model.clone(),
        )
    });
    let title = if sender == "system" {
        "System message".to_string()
    } else {
        format!("Message from {sender}")
    };
    acc.completed_at = acc.completed_at.max(step_ts);
    acc.items.push(CanonicalItem::SystemNotice {
        native_key: format!("step:{}:sysmsg", step.step_index),
        title,
        message: body_trimmed.to_string(),
        started_at: step_ts,
        completed_at: step_ts,
    });
}

pub(crate) fn looks_like_uuid(s: &str) -> bool {
    uuid::Uuid::parse_str(s.trim()).is_ok()
}

fn extract_completed_at_timestamp(content: &str) -> Option<DateTime<Utc>> {
    for line in content.lines().take(6) {
        if let Some(rest) = line.strip_prefix("Completed At:")
            && let Ok(dt) = DateTime::parse_from_rfc3339(rest.trim())
        {
            return Some(dt.with_timezone(&Utc));
        }
    }
    None
}

fn strip_step_timestamps(content: &str) -> String {
    let mut lines = content.lines().peekable();
    while let Some(&line) = lines.peek() {
        let trimmed = line.trim();
        if trimmed.starts_with("Created At:") || trimmed.starts_with("Completed At:") {
            lines.next();
        } else {
            break;
        }
    }
    lines.collect::<Vec<_>>().join("\n").trim().to_string()
}

fn classify_antigravity_error(msg: &str) -> String {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("quota") || lower.contains("429") || lower.contains("resource_exhausted") {
        "usage_limit".to_string()
    } else if lower.contains("auth") || lower.contains("sign in") || lower.contains("401") {
        "auth".to_string()
    } else {
        "provider_error".to_string()
    }
}

fn collect_pr_links(
    text: &str,
    ts: DateTime<Utc>,
    seen: &mut HashSet<String>,
    out: &mut Vec<PullRequestRef>,
) {
    for token in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '(' | ')' | '[' | ']' | '<' | '>' | '"' | '\'' | ',' | '`'
            )
    }) {
        let candidate = token.trim_end_matches(['.', ';', ':']);
        let Some(rest) = candidate
            .strip_prefix("https://github.com/")
            .or_else(|| candidate.strip_prefix("http://github.com/"))
        else {
            continue;
        };
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() >= 4
            && parts[2] == "pull"
            && let Ok(num) = parts[3].parse::<u64>()
            && !parts[0].is_empty()
            && !parts[1].is_empty()
        {
            let clean_url = format!("https://github.com/{}/{}/pull/{num}", parts[0], parts[1]);
            if seen.insert(clean_url.clone()) {
                out.push(PullRequestRef {
                    number: num,
                    url: clean_url,
                    repository: format!("{}/{}", parts[0], parts[1]),
                    linked_at: ts,
                });
            }
        }
    }
}

struct TurnAcc {
    native_turn_key: String,
    user_message_id_key: String,
    user_text: String,
    user_attachments: Vec<CanonicalAttachment>,
    started_at: DateTime<Utc>,
    completed_at: DateTime<Utc>,
    model_selection: ModelSelection,
    last_assistant_key: Option<String>,
    token_usage: Option<TokenUsage>,
    last_context_usage: Option<TokenUsage>,
    items: Vec<CanonicalItem>,
}

impl TurnAcc {
    fn new(
        native_turn_key: String,
        user_message_id_key: String,
        user_text: String,
        user_attachments: Vec<CanonicalAttachment>,
        started_at: DateTime<Utc>,
        model_selection: ModelSelection,
    ) -> Self {
        Self {
            native_turn_key,
            user_message_id_key,
            user_text,
            user_attachments,
            started_at,
            completed_at: started_at,
            model_selection,
            last_assistant_key: None,
            token_usage: None,
            last_context_usage: None,
            items: Vec::new(),
        }
    }

    fn add_usage(&mut self, call: &TokenUsage) {
        match &mut self.token_usage {
            None => self.token_usage = Some(call.clone()),
            Some(acc) => {
                acc.input_tokens = acc.input_tokens.saturating_add(call.input_tokens);
                acc.output_tokens = acc.output_tokens.saturating_add(call.output_tokens);
                acc.cached_input_tokens = acc
                    .cached_input_tokens
                    .saturating_add(call.cached_input_tokens);
                acc.max_context_tokens = acc.max_context_tokens.max(call.max_context_tokens);
                for m in &call.models {
                    if !acc.models.contains(m) {
                        acc.models.push(m.clone());
                    }
                }
            }
        }
    }

    fn finish(self, ordinal: u32, fallback_model: &ModelSelection) -> CanonicalTurn {
        let model_selection = if self.model_selection.model.is_empty() {
            fallback_model.clone()
        } else {
            self.model_selection
        };
        CanonicalTurn {
            ordinal,
            native_turn_key: self.native_turn_key,
            native_last_assistant_uuid: self.last_assistant_key,
            user_message_id_key: self.user_message_id_key,
            user_text: self.user_text,
            user_attachments: self.user_attachments,
            is_compact_summary: false,
            started_at: self.started_at,
            completed_at: self.completed_at.max(self.started_at),
            model_selection,
            token_usage: self.token_usage,
            last_context_usage: self.last_context_usage,
            items: self.items,
        }
    }
}

pub(crate) fn summarize_antigravity_prompt(text: &str) -> String {
    let first_line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("Antigravity session");
    let cleaned = first_line.trim_start_matches('#').trim();
    if cleaned.chars().count() <= 80 {
        cleaned.to_string()
    } else {
        let mut s: String = cleaned.chars().take(77).collect();
        s.push_str("...");
        s
    }
}
