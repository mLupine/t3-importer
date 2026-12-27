use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde_json::{Value, json};

use crate::claude::path_guard::{deterministic_file_mtime, expected_owner_uid};
use crate::codex::CodexSourceConfig;
use crate::codex::artifacts::{
    is_real_codex_model, load_contained_local_image, make_codex_model_selection,
};
use crate::codex::sqlite::{
    PendingTurnItem, RawHistoryTurn, SubagentParentPolicy, SubagentSpawnRequest,
    collect_codex_attachment_paths_from_text, convert_structured_codex_item,
    extract_error_message_str, extract_prs_from_text, extract_todo_steps, map_file_change_op,
    merge_prs, parse_item_status, parse_subagent_source_field, parse_subagent_source_value,
    ts_from_epoch_opt,
};
use crate::model::{
    CanonicalAttachment, CanonicalItem, InteractionMode, ItemStatus, ModelSelection,
    PullRequestRef, TokenUsage,
};

const DEFAULT_CODEX_MAX_CONTEXT: u64 = 258_400;

#[derive(Debug, Clone)]
pub(crate) struct RolloutHeaderProbe {
    pub session_id: Option<String>,
    pub filename_matches_session_id: bool,
    pub has_segment_suffix: bool,
    pub history_base_thread_id: Option<String>,
    pub history_base_end_ordinal_exclusive: Option<i64>,
    pub cwd: Option<PathBuf>,
    pub title_preview: Option<String>,
    pub originator: Option<String>,
    pub source: String,
    pub is_subagent: bool,
    pub subagent_parent_id: Option<String>,
    pub agent_nickname: Option<String>,
    pub agent_role: Option<String>,
    pub is_external_mirror: bool,
    pub has_conversation_record: bool,
}

/// Fast header probe for an on-disk Codex rollout `.jsonl` file.
/// H2 invariant: forked subagent rollouts contain TWO `session_meta` lines (line 0 = child's own
/// `session_meta`, line 1 = forked parent's `session_meta`). We ONLY adopt identity fields from
/// the FIRST `session_meta` so a child rollout can NEVER hijack its parent's session ID!
pub(crate) fn probe_codex_rollout_header(path: &Path) -> Option<RolloutHeaderProbe> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut raw_buf = Vec::with_capacity(4096);
    let (filename_id, has_segment_suffix) = parse_rollout_filename_parts(path);

    let mut probe = RolloutHeaderProbe {
        session_id: filename_id.clone(),
        filename_matches_session_id: true,
        has_segment_suffix,
        history_base_thread_id: None,
        history_base_end_ordinal_exclusive: None,
        cwd: None,
        title_preview: None,
        originator: None,
        source: String::new(),
        is_subagent: false,
        subagent_parent_id: None,
        agent_nickname: None,
        agent_role: None,
        is_external_mirror: false,
        has_conversation_record: false,
    };
    let mut saw_first_session_meta = false;

    for idx in 0..4_000 {
        if idx >= 120
            && probe.has_conversation_record
            && probe.session_id.is_some()
            && probe.cwd.is_some()
            && probe.title_preview.is_some()
        {
            break;
        }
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
        let rtype = v.get("type").and_then(Value::as_str).unwrap_or("");
        let payload = v.get("payload").unwrap_or(&Value::Null);

        match rtype {
            "session_meta" if !saw_first_session_meta => {
                saw_first_session_meta = true;
                if let Some(id) = payload
                    .get("id")
                    .or_else(|| payload.get("session_id"))
                    .and_then(Value::as_str)
                    && !id.trim().is_empty()
                {
                    let clean_id = id.trim().to_string();
                    probe.filename_matches_session_id =
                        filename_id.as_deref() == Some(clean_id.as_str());
                    probe.session_id = Some(clean_id);
                }
                if let Some(hb) = payload.get("history_base") {
                    probe.history_base_thread_id = hb
                        .get("thread_id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .map(|s| s.trim().to_string());
                    probe.history_base_end_ordinal_exclusive =
                        hb.get("end_ordinal_exclusive").and_then(Value::as_i64);
                }
                if let Some(c) = payload.get("cwd").and_then(Value::as_str)
                    && !c.trim().is_empty()
                {
                    probe.cwd = Some(PathBuf::from(c));
                }
                if let Some(o) = payload.get("originator").and_then(Value::as_str)
                    && !o.trim().is_empty()
                {
                    probe.originator = Some(o.trim().to_string());
                }
                if let Some(nv) = payload.get("agent_nickname").and_then(Value::as_str)
                    && !nv.trim().is_empty()
                {
                    probe.agent_nickname = Some(nv.trim().to_string());
                }
                if let Some(rv) = payload.get("agent_role").and_then(Value::as_str)
                    && !rv.trim().is_empty()
                {
                    probe.agent_role = Some(rv.trim().to_string());
                }
                if let Some(src_val) = payload.get("source") {
                    if let Some(s) = src_val.as_str() {
                        probe.source = s.to_string();
                        let (is_sa, parent, nick, role) = parse_subagent_source_field(s);
                        if is_sa {
                            probe.is_subagent = true;
                            if probe.subagent_parent_id.is_none() {
                                probe.subagent_parent_id = parent;
                            }
                            if probe.agent_nickname.is_none() {
                                probe.agent_nickname = nick;
                            }
                            if probe.agent_role.is_none() {
                                probe.agent_role = role;
                            }
                        }
                    } else if src_val.is_object() {
                        probe.source = serde_json::to_string(src_val).unwrap_or_default();
                        let (is_sa, parent, nick, role) = parse_subagent_source_value(src_val);
                        if is_sa {
                            probe.is_subagent = true;
                            if probe.subagent_parent_id.is_none() {
                                probe.subagent_parent_id = parent;
                            }
                            if probe.agent_nickname.is_none() {
                                probe.agent_nickname = nick;
                            }
                            if probe.agent_role.is_none() {
                                probe.agent_role = role;
                            }
                        }
                    }
                }
            }
            "turn_context" => {
                if probe.cwd.is_none()
                    && let Some(c) = payload.get("cwd").and_then(Value::as_str)
                    && !c.trim().is_empty()
                {
                    probe.cwd = Some(PathBuf::from(c));
                }
            }
            "event_msg" => {
                let et = payload.get("type").and_then(Value::as_str).unwrap_or("");
                if et == "item_completed" {
                    probe.has_conversation_record = true;
                    if probe.title_preview.is_none()
                        && let Some(item) = payload.get("item")
                        && matches!(
                            item.get("type").and_then(Value::as_str),
                            Some("UserMessage" | "userMessage")
                        )
                        && let Some(arr) = item.get("content").and_then(Value::as_array)
                    {
                        let txt: String = arr
                            .iter()
                            .filter_map(|c| c.get("text").and_then(Value::as_str))
                            .collect::<Vec<_>>()
                            .join(" ");
                        if txt.trim_start().starts_with("<EXTERNAL SESSION IMPORTED>") {
                            probe.is_external_mirror = true;
                        }
                        if let Some(clean) = summarize_user_prompt(&txt) {
                            probe.title_preview = Some(clean);
                        }
                    }
                } else if et == "user_message"
                    && let Some(msg) = payload.get("message").and_then(Value::as_str)
                {
                    probe.has_conversation_record = true;
                    if msg.trim_start().starts_with("<EXTERNAL SESSION IMPORTED>") {
                        probe.is_external_mirror = true;
                    }
                    if probe.title_preview.is_none() {
                        probe.title_preview = summarize_user_prompt(msg);
                    }
                }
            }
            "response_item" => {
                let inh = v
                    .pointer("/metadata/inherited_user_message")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if inh {
                    continue;
                }
                let ptype = payload.get("type").and_then(Value::as_str).unwrap_or("");
                if ptype == "message" {
                    let role = payload.get("role").and_then(Value::as_str).unwrap_or("");
                    if role == "user" || role == "assistant" {
                        let txt = extract_response_message_text(payload);
                        if role == "user" && is_codex_injected_user_preamble(&txt) {
                            continue;
                        }
                        probe.has_conversation_record = true;
                        if role == "user" {
                            if txt.trim_start().starts_with("<EXTERNAL SESSION IMPORTED>") {
                                probe.is_external_mirror = true;
                            }
                            if probe.title_preview.is_none() {
                                probe.title_preview = summarize_user_prompt(&txt);
                            }
                        }
                    }
                } else if matches!(
                    ptype,
                    "agent_message" | "function_call" | "custom_tool_call"
                ) {
                    probe.has_conversation_record = true;
                }
            }
            _ => {}
        }
    }

    Some(probe)
}

pub(crate) fn parse_rollout_filename_parts(path: &Path) -> (Option<String>, bool) {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return (None, false);
    };
    if let Some(rest) = stem.strip_prefix("rollout-")
        && rest.len() > 20
        && rest.as_bytes()[19] == b'-'
    {
        let raw_tail = &rest[20..];
        if let Some((base_id, seg_suffix)) = raw_tail.split_once('_') {
            if !base_id.is_empty() {
                return (Some(base_id.to_string()), !seg_suffix.is_empty());
            }
        } else if !raw_tail.is_empty() {
            return (Some(raw_tail.to_string()), false);
        }
    }
    (Some(stem.to_string()), false)
}

pub(crate) fn summarize_user_prompt(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || is_codex_injected_user_preamble(trimmed) {
        return None;
    }
    let single_line: String = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.is_empty() {
        return None;
    }
    let mut out = String::new();
    for (idx, ch) in single_line.chars().enumerate() {
        if idx >= 80 {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    Some(out)
}

pub(crate) fn is_codex_injected_user_preamble(text: &str) -> bool {
    let t = text.trim();
    (t.starts_with("<environment_context>") && t.ends_with("</environment_context>"))
        || (t.starts_with("<permissions instructions>")
            && t.ends_with("</permissions instructions>"))
        || (t.starts_with("# AGENTS.md instructions for ") && t.ends_with("</INSTRUCTIONS>"))
        || (t.starts_with("<collaboration_mode>") && t.ends_with("</collaboration_mode>"))
}

pub(crate) struct ParsedRollout {
    pub cwd: Option<PathBuf>,
    pub originator: Option<String>,
    pub source: String,
    pub git_branch: Option<String>,
    pub model: Option<String>,
    pub reasoning_effort: Option<String>,
    pub service_tier: Option<String>,
    pub approval_policy: Option<String>,
    pub sandbox_policy: Option<String>,
    pub interaction_mode: InteractionMode,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub last_agent_message: Option<String>,
    pub is_external_mirror: bool,
    pub turn_models: HashMap<String, ModelSelection>,
    pub turn_usages: HashMap<String, (TokenUsage, TokenUsage)>,
    pub latest_context_usage: Option<TokenUsage>,
    pub raw_turns: Vec<RawHistoryTurn>,
    pub rolled_back_turn_ids: HashSet<String>,
    pub rolled_back_prompts: Vec<(DateTime<Utc>, String)>,
    pub referenced_paths: BTreeSet<PathBuf>,
    pub pull_requests: Vec<PullRequestRef>,
    pub warnings: Vec<String>,
}

struct TurnAccumulator {
    turn_id: String,
    rollout_ordinal: i64,
    started_at: DateTime<Utc>,
    completed_at: DateTime<Utc>,
    has_item_completed: bool,
    ic_user_key: Option<String>,
    ic_user_text: String,
    ic_user_atts: Vec<CanonicalAttachment>,
    ic_items: Vec<PendingTurnItem>,
    ri_user_key: Option<String>,
    ri_user_text: String,
    ri_user_atts: Vec<CanonicalAttachment>,
    ri_items: Vec<PendingTurnItem>,
    supplemental_fn_items: Vec<PendingTurnItem>,
    turn_errors: Vec<PendingTurnItem>,
}

impl TurnAccumulator {
    fn new(turn_id: String, rollout_ordinal: i64, ts: DateTime<Utc>) -> Self {
        Self {
            turn_id,
            rollout_ordinal,
            started_at: ts,
            completed_at: ts,
            has_item_completed: false,
            ic_user_key: None,
            ic_user_text: String::new(),
            ic_user_atts: Vec::new(),
            ic_items: Vec::new(),
            ri_user_key: None,
            ri_user_text: String::new(),
            ri_user_atts: Vec::new(),
            ri_items: Vec::new(),
            supplemental_fn_items: Vec::new(),
            turn_errors: Vec::new(),
        }
    }

    fn into_raw_turn(self) -> Option<RawHistoryTurn> {
        let (user_key, user_text, user_atts, mut items) = if self.has_item_completed {
            let (uk, ut, ua) = if self.ic_user_key.is_some()
                || !self.ic_user_text.is_empty()
                || !self.ic_user_atts.is_empty()
            {
                (self.ic_user_key, self.ic_user_text, self.ic_user_atts)
            } else {
                (self.ri_user_key, self.ri_user_text, self.ri_user_atts)
            };
            let mut merged = self.ic_items;
            // Preserve any mid-turn steering user message that was only logged as an untagged
            // `response_item` (without duplicating the turn prompt or an `ic_items` steer item),
            // inserting it in chronological position by `started_at`.
            for ri in self.ri_items {
                if let PendingTurnItem::Ready(CanonicalItem::SteeringUserMessage {
                    ref text,
                    ref attachments,
                    started_at: steer_ts,
                    ..
                }) = ri
                {
                    let trimmed = text.trim();
                    let dup_of_prompt = !trimmed.is_empty() && trimmed == ut.trim();
                    let dup_in_ic = merged.iter().any(|existing| {
                        matches!(
                            existing,
                            PendingTurnItem::Ready(CanonicalItem::SteeringUserMessage {
                                text: ex_text,
                                ..
                            }) if !trimmed.is_empty() && ex_text.trim() == trimmed
                        )
                    });
                    if !dup_of_prompt
                        && (!dup_in_ic || (!attachments.is_empty() && trimmed.is_empty()))
                    {
                        let pos = merged
                            .iter()
                            .position(|ex| pending_item_started_at(ex) > steer_ts)
                            .unwrap_or(merged.len());
                        merged.insert(pos, ri);
                    }
                }
            }
            merged.extend(self.supplemental_fn_items);
            merged.extend(self.turn_errors);
            (uk, ut, ua, merged)
        } else {
            let mut merged = self.ri_items;
            merged.extend(self.turn_errors);
            (
                self.ri_user_key,
                self.ri_user_text,
                self.ri_user_atts,
                merged,
            )
        };

        if user_text.trim().is_empty() && user_atts.is_empty() && items.is_empty() {
            return None;
        }
        let completed_at = self.completed_at.max(self.started_at);
        for it in &mut items {
            if let PendingTurnItem::SubagentSpawn(req) = it
                && req.ts < self.started_at
            {
                req.ts = self.started_at;
            }
        }
        Some(RawHistoryTurn {
            user_message_id_key: user_key.unwrap_or_else(|| format!("user:{}", self.turn_id)),
            turn_id: self.turn_id,
            rollout_ordinal: self.rollout_ordinal,
            started_at: self.started_at,
            completed_at,
            user_text,
            user_attachments: user_atts,
            pending_items: items,
        })
    }
}

/// Parses an ordered sequence of Codex rollout `.jsonl` segment files (`[base, seg_1, ...]`)
/// as ONE unified stream with shared `record_seq`, `synthetic_turn_seq`, `turns_by_id`,
/// `turn_order`, `active_turn_id`, and `call_outputs`:
/// - Pass A indexes `function_call_output` / `custom_tool_call_output` payloads across all segments
///   while honoring `history_base.end_ordinal_exclusive` cutoffs from later segments.
/// - Pass B streams all segments into shared turn accumulators so split turns, cross-segment
///   `thread_rolled_back` events, un-ID'd classic messages, synthetic `codex-turn-*` numbers,
///   and multi-error turns never collide or oscillate on Pass 2.
pub(crate) fn parse_codex_rollout_files(
    cfg: &CodexSourceConfig,
    paths: &[PathBuf],
    policy: &SubagentParentPolicy<'_>,
    already_claimed_children: &mut HashSet<String>,
) -> Result<ParsedRollout> {
    anyhow::ensure!(!paths.is_empty(), "no Codex rollout paths provided");
    let primary_path = &paths[0];
    let fallback_mtime = deterministic_file_mtime(primary_path);
    let expected_uid = expected_owner_uid(primary_path);

    // Pre-compute exclusive ordinal cutoffs (`history_base.end_ordinal_exclusive`) imposed by
    // later continuation segments on earlier segments of the SAME thread (ignoring segment 0's
    // own parent-fork `history_base` where `history_base.thread_id != session_id`).
    let seg_probes: Vec<Option<RolloutHeaderProbe>> = paths
        .iter()
        .map(|p| probe_codex_rollout_header(p))
        .collect();
    let root_sid: Option<String> = seg_probes
        .first()
        .and_then(|p| p.as_ref())
        .and_then(|p| p.session_id.clone());
    let mut seg_ordinal_cutoffs: Vec<Option<i64>> = vec![None; paths.len()];
    for (j, probe_opt) in seg_probes.iter().enumerate().skip(1) {
        if let Some(pj) = probe_opt
            && let Some(cutoff) = pj.history_base_end_ordinal_exclusive
        {
            let same_thread = match (&pj.history_base_thread_id, &root_sid) {
                (Some(hb_tid), Some(rsid)) => hb_tid == rsid,
                _ => true,
            };
            if same_thread {
                for slot in seg_ordinal_cutoffs.iter_mut().take(j) {
                    *slot = Some(slot.map_or(cutoff, |prev| prev.min(cutoff)));
                }
            }
        }
    }

    let mut call_outputs: HashMap<String, Value> = HashMap::new();
    let mut warnings: Vec<String> = Vec::new();
    for (seg_idx, path) in paths.iter().enumerate() {
        let seg_cutoff = seg_ordinal_cutoffs[seg_idx];
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut reader = BufReader::new(file);
        let mut raw_buf = Vec::with_capacity(8192);
        let mut line_no = 0usize;
        loop {
            raw_buf.clear();
            let n = reader
                .read_until(b'\n', &mut raw_buf)
                .with_context(|| format!("reading {}", path.display()))?;
            if n == 0 {
                break;
            }
            line_no += 1;
            let Ok(line) = std::str::from_utf8(&raw_buf) else {
                warnings.push(format!(
                    "skipped invalid UTF-8 at {}:{}",
                    path.display(),
                    line_no
                ));
                continue;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
                warnings.push(format!(
                    "skipped malformed JSON at {}:{}",
                    path.display(),
                    line_no
                ));
                continue;
            };
            if let (Some(cutoff), Some(explicit_ord)) =
                (seg_cutoff, v.get("ordinal").and_then(Value::as_i64))
                && explicit_ord >= cutoff
                && v.get("type").and_then(Value::as_str) != Some("session_meta")
            {
                continue;
            }
            if v.get("type").and_then(Value::as_str) == Some("response_item") {
                if v.pointer("/metadata/inherited_user_message")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    continue;
                }
                if let Some(p) = v.get("payload") {
                    let pt = p.get("type").and_then(Value::as_str).unwrap_or("");
                    if matches!(pt, "function_call_output" | "custom_tool_call_output")
                        && let Some(cid) = p.get("call_id").and_then(Value::as_str)
                        && !cid.is_empty()
                        && let Some(out_v) = p.get("output")
                    {
                        call_outputs.insert(cid.to_string(), out_v.clone());
                    }
                }
            }
        }
    }

    let mut cwd: Option<PathBuf> = None;
    let mut originator: Option<String> = None;
    let mut source = String::new();
    let mut git_branch: Option<String> = None;
    let mut model: Option<String> = None;
    let mut reasoning_effort: Option<String> = None;
    let mut service_tier: Option<String> = None;
    let mut approval_policy: Option<String> = None;
    let mut sandbox_policy: Option<String> = None;
    let mut interaction_mode = InteractionMode::Default;
    let mut first_ts: Option<DateTime<Utc>> = None;
    let mut last_ts: Option<DateTime<Utc>> = None;
    let mut last_agent_message: Option<String> = None;
    let mut is_external_mirror = false;

    let mut turn_models: HashMap<String, ModelSelection> = HashMap::new();
    let mut turn_max_ctx: HashMap<String, u64> = HashMap::new();
    let mut current_max_ctx: u64 = DEFAULT_CODEX_MAX_CONTEXT;
    let mut turn_usages: HashMap<String, (TokenUsage, TokenUsage)> = HashMap::new();
    let mut latest_context_usage: Option<TokenUsage> = None;
    let mut referenced_paths: BTreeSet<PathBuf> = BTreeSet::new();
    let mut pull_requests: Vec<PullRequestRef> = Vec::new();
    let mut rolled_back_turn_ids: HashSet<String> = HashSet::new();
    let mut rolled_back_prompts: Vec<(DateTime<Utc>, String)> = Vec::new();

    let mut turn_order: Vec<String> = Vec::new();
    let mut turns_by_id: HashMap<String, TurnAccumulator> = HashMap::new();
    let mut active_turn_id: Option<String> = None;
    let mut active_turn_open = false;
    let mut synthetic_turn_seq = 0u32;
    let mut record_seq = 0usize;

    let ensure_acc = |tid: &str,
                      ord: i64,
                      ts: DateTime<Utc>,
                      order: &mut Vec<String>,
                      map: &mut HashMap<String, TurnAccumulator>| {
        if !map.contains_key(tid) {
            order.push(tid.to_string());
            map.insert(
                tid.to_string(),
                TurnAccumulator::new(tid.to_string(), ord, ts),
            );
        }
        let acc = map.get_mut(tid).expect("inserted");
        if ts > acc.completed_at {
            acc.completed_at = ts;
        }
    };

    for (seg_idx, path) in paths.iter().enumerate() {
        let seg_cutoff = seg_ordinal_cutoffs[seg_idx];
        let mut saw_segment_session_meta = false;
        let mut clipped_turn_has_native_id = false;
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut reader = BufReader::new(file);
        let mut raw_buf = Vec::with_capacity(8192);

        loop {
            raw_buf.clear();
            let n = reader.read_until(b'\n', &mut raw_buf)?;
            if n == 0 {
                break;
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
            record_seq += 1;
            let explicit_ord = v.get("ordinal").and_then(Value::as_i64);
            let rtype = v.get("type").and_then(Value::as_str).unwrap_or("");
            let rec_ts = v
                .get("timestamp")
                .and_then(Value::as_str)
                .and_then(parse_rfc3339)
                .unwrap_or_else(|| last_ts.unwrap_or(fallback_mtime));
            let payload = v.get("payload").unwrap_or(&Value::Null);

            if let (Some(cutoff), Some(eord)) = (seg_cutoff, explicit_ord)
                && eord >= cutoff
                && rtype != "session_meta"
            {
                // Record any turn IDs (or un-ID'd user prompts when the clipped turn lacked a real
                // native `turn_id`) that started at/after `cutoff` so `merge_hybrid_turns` also
                // drops superseded turns still sitting in `thread_history`!
                if rtype == "event_msg"
                    && payload.get("type").and_then(Value::as_str) == Some("task_started")
                {
                    clipped_turn_has_native_id = payload
                        .get("turn_id")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.is_empty());
                }
                if let Some(clipped_tid) = extract_record_turn_id(rtype, payload) {
                    clipped_turn_has_native_id = true;
                    if !turns_by_id.contains_key(&clipped_tid) {
                        rolled_back_turn_ids.insert(clipped_tid);
                    }
                } else if !clipped_turn_has_native_id
                    && rtype == "response_item"
                    && !v
                        .pointer("/metadata/inherited_user_message")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                    && payload.get("type").and_then(Value::as_str) == Some("message")
                    && payload.get("role").and_then(Value::as_str) == Some("user")
                {
                    let ptxt = extract_response_message_text(payload);
                    if !ptxt.trim().is_empty() && !is_codex_injected_user_preamble(&ptxt) {
                        rolled_back_prompts.push((rec_ts, ptxt));
                    }
                }
                continue;
            }
            let rec_ord = explicit_ord.unwrap_or(record_seq as i64);

            if first_ts.is_none() {
                first_ts = Some(rec_ts);
            }
            last_ts = Some(last_ts.map_or(rec_ts, |prev| prev.max(rec_ts)));

            match rtype {
                "session_meta" if !saw_segment_session_meta => {
                    saw_segment_session_meta = true;
                    if let Some(ts_meta) = payload
                        .get("timestamp")
                        .and_then(Value::as_str)
                        .and_then(parse_rfc3339)
                    {
                        first_ts = Some(first_ts.map_or(ts_meta, |prev| prev.min(ts_meta)));
                    }
                    if cwd.is_none()
                        && let Some(c) = payload.get("cwd").and_then(Value::as_str)
                        && !c.trim().is_empty()
                    {
                        cwd = Some(PathBuf::from(c));
                    }
                    if originator.is_none()
                        && let Some(o) = payload.get("originator").and_then(Value::as_str)
                        && !o.trim().is_empty()
                    {
                        originator = Some(o.trim().to_string());
                    }
                    if git_branch.is_none()
                        && let Some(b) = payload.pointer("/git/branch").and_then(Value::as_str)
                        && !b.trim().is_empty()
                    {
                        git_branch = Some(b.trim().to_string());
                    }
                    if source.is_empty()
                        && let Some(src_val) = payload.get("source")
                    {
                        if let Some(s) = src_val.as_str() {
                            source = s.to_string();
                        } else if src_val.is_object() {
                            source = serde_json::to_string(src_val).unwrap_or_default();
                        }
                    }
                }
                "turn_context" => {
                    if let Some(c) = payload.get("cwd").and_then(Value::as_str)
                        && !c.trim().is_empty()
                        && cwd.is_none()
                    {
                        cwd = Some(PathBuf::from(c));
                    }
                    if let Some(m) = payload.get("model").and_then(Value::as_str)
                        && is_real_codex_model(m)
                    {
                        model = Some(m.trim().to_string());
                    }
                    if let Some(eff) = payload
                        .get("effort")
                        .or_else(|| payload.get("reasoning_effort"))
                        .and_then(Value::as_str)
                        && !eff.trim().is_empty()
                    {
                        reasoning_effort = Some(eff.trim().to_string());
                    }
                    if let Some(st) = payload.get("service_tier").and_then(Value::as_str)
                        && !st.trim().is_empty()
                    {
                        service_tier = Some(st.trim().to_string());
                    }
                    if let Some(ap) = payload.get("approval_policy") {
                        approval_policy = Some(json_or_str_to_string(ap));
                    }
                    if let Some(sp) = payload
                        .get("sandbox_policy")
                        .or_else(|| payload.get("permission_profile"))
                    {
                        sandbox_policy = Some(json_or_str_to_string(sp));
                    }
                    if payload
                        .pointer("/collaboration_mode/mode")
                        .and_then(Value::as_str)
                        == Some("plan")
                    {
                        interaction_mode = InteractionMode::Plan;
                    }
                    if let Some(tid) = payload.get("turn_id").and_then(Value::as_str)
                        && !tid.is_empty()
                    {
                        if tid.starts_with("external-import-turn-") {
                            is_external_mirror = true;
                        }
                        if let Some(ref m) = model {
                            turn_models.insert(
                                tid.to_string(),
                                make_codex_model_selection(
                                    m,
                                    reasoning_effort.as_deref(),
                                    service_tier.as_deref(),
                                ),
                            );
                        }
                    }
                }
                "token_usage_record" => {
                    let tid = payload
                        .get("turn_id")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned)
                        .or_else(|| active_turn_id.clone());
                    let rec_model = payload
                        .get("model")
                        .and_then(Value::as_str)
                        .filter(|m| is_real_codex_model(m))
                        .map(|m| m.trim().to_string());
                    if let Some(ref rm) = rec_model
                        && model.is_none()
                    {
                        model = Some(rm.clone());
                    }
                    if let Some(tid_s) = tid {
                        let max_ctx = turn_max_ctx.get(&tid_s).copied().unwrap_or(current_max_ctx);
                        if let (Some(call_u), Some(turn_u)) = (
                            parse_codex_usage_obj(
                                payload.get("usage"),
                                rec_model.as_deref().or(model.as_deref()),
                                max_ctx,
                            ),
                            parse_codex_usage_obj(
                                payload
                                    .get("turn_token_usage")
                                    .or_else(|| payload.get("usage")),
                                rec_model.as_deref().or(model.as_deref()),
                                max_ctx,
                            ),
                        ) {
                            latest_context_usage = Some(call_u.clone());
                            turn_usages.insert(tid_s, (turn_u, call_u));
                        }
                    }
                }
                "compacted" => {
                    if let Some(ref tid) = active_turn_id {
                        ensure_acc(tid, rec_ord, rec_ts, &mut turn_order, &mut turns_by_id);
                        if let Some(acc) = turns_by_id.get_mut(tid) {
                            acc.ri_items
                                .push(PendingTurnItem::Ready(CanonicalItem::Compaction {
                                    native_key: format!("compacted:{record_seq}"),
                                    before_tokens: None,
                                    after_tokens: None,
                                    started_at: rec_ts,
                                    completed_at: rec_ts,
                                }));
                        }
                    }
                }
                "event_msg" => {
                    let et = payload.get("type").and_then(Value::as_str).unwrap_or("");
                    match et {
                        "thread_settings_applied" => {
                            if let Some(ts_obj) = payload.get("thread_settings") {
                                if let Some(m) = ts_obj.get("model").and_then(Value::as_str)
                                    && is_real_codex_model(m)
                                {
                                    model = Some(m.trim().to_string());
                                }
                                if let Some(eff) =
                                    ts_obj.get("reasoning_effort").and_then(Value::as_str)
                                    && !eff.trim().is_empty()
                                {
                                    reasoning_effort = Some(eff.trim().to_string());
                                }
                                if let Some(st) = ts_obj.get("service_tier").and_then(Value::as_str)
                                    && !st.trim().is_empty()
                                {
                                    service_tier = Some(st.trim().to_string());
                                }
                                if let Some(ap) = ts_obj.get("approval_policy") {
                                    approval_policy = Some(json_or_str_to_string(ap));
                                }
                                if let Some(sp) = ts_obj.get("permission_profile") {
                                    sandbox_policy = Some(json_or_str_to_string(sp));
                                }
                                if ts_obj
                                    .pointer("/collaboration_mode/mode")
                                    .and_then(Value::as_str)
                                    == Some("plan")
                                {
                                    interaction_mode = InteractionMode::Plan;
                                }
                            }
                        }
                        "task_started" => {
                            if let Some(w) = payload
                                .get("model_context_window")
                                .and_then(Value::as_u64)
                                .filter(|&w| w > 0)
                            {
                                current_max_ctx = w;
                            }
                            if payload
                                .get("collaboration_mode_kind")
                                .and_then(Value::as_str)
                                == Some("plan")
                            {
                                interaction_mode = InteractionMode::Plan;
                            }
                            let tid = payload
                                .get("turn_id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(ToOwned::to_owned)
                                .unwrap_or_else(|| {
                                    synthetic_turn_seq += 1;
                                    format!("codex-turn-{synthetic_turn_seq}")
                                });
                            let started = ts_from_epoch_opt(
                                payload.get("started_at").and_then(Value::as_i64),
                                None,
                            )
                            .unwrap_or(rec_ts);
                            rolled_back_turn_ids.remove(&tid);
                            turn_max_ctx.insert(tid.clone(), current_max_ctx);
                            ensure_acc(&tid, rec_ord, started, &mut turn_order, &mut turns_by_id);
                            active_turn_id = Some(tid);
                            active_turn_open = true;
                        }
                        "turn_aborted" => {
                            active_turn_open = false;
                        }
                        "task_complete" | "turn_failed" | "error" => {
                            if et == "task_complete" || et == "turn_failed" {
                                active_turn_open = false;
                            }
                            if let Some(msg) = payload
                                .get("last_agent_message")
                                .and_then(Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                            {
                                last_agent_message = Some(msg.to_string());
                            }
                            let target_tid = payload
                                .get("turn_id")
                                .and_then(Value::as_str)
                                .map(ToOwned::to_owned)
                                .or_else(|| active_turn_id.clone());
                            if let Some(tid) = target_tid {
                                let ended = ts_from_epoch_opt(
                                    payload.get("completed_at").and_then(Value::as_i64),
                                    None,
                                )
                                .unwrap_or(rec_ts);
                                if let Some(acc) = turns_by_id.get_mut(&tid) {
                                    if ended > acc.completed_at {
                                        acc.completed_at = ended;
                                    }
                                    // L11: Emit `Turn failed` error item when `task_complete.error` or `error` event is present.
                                    let err_msg = if let Some(err_val) = payload.get("error")
                                        && !err_val.is_null()
                                    {
                                        Some(match err_val {
                                            Value::String(s) => extract_error_message_str(s),
                                            other => other
                                                .get("message")
                                                .and_then(Value::as_str)
                                                .map(ToOwned::to_owned)
                                                .unwrap_or_else(|| {
                                                    serde_json::to_string(other).unwrap_or_default()
                                                }),
                                        })
                                    } else if et != "task_complete" {
                                        payload
                                            .get("message")
                                            .and_then(Value::as_str)
                                            .filter(|s| !s.trim().is_empty())
                                            .map(ToOwned::to_owned)
                                    } else {
                                        None
                                    };

                                    if let Some(em) = err_msg
                                        && !em.trim().is_empty()
                                    {
                                        // Deduplicate identical error messages within a turn, and give
                                        // distinct error events unique deterministic keys so re-applying
                                        // a multi-error turn is always a 0-mutation no-op!
                                        let already_recorded = acc.turn_errors.iter().any(|item| {
                                            matches!(
                                                item,
                                                PendingTurnItem::Ready(CanonicalItem::Error {
                                                    message,
                                                    ..
                                                }) if message == &em
                                            )
                                        });
                                        if !already_recorded {
                                            let err_idx = acc.turn_errors.len();
                                            let err_key = if err_idx == 0 {
                                                format!("{tid}:turn-error")
                                            } else {
                                                format!("{tid}:turn-error:{err_idx}")
                                            };
                                            acc.turn_errors.push(PendingTurnItem::Ready(
                                                CanonicalItem::Error {
                                                    native_key: err_key,
                                                    title: "Turn failed".to_string(),
                                                    message: em,
                                                    code: "codex_turn_error".to_string(),
                                                    class: "provider".to_string(),
                                                    retryable: false,
                                                    started_at: ended,
                                                    completed_at: ended,
                                                },
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        "thread_rolled_back" => {
                            let n_drop = payload
                                .get("num_turns")
                                .and_then(Value::as_u64)
                                .unwrap_or(0) as usize;
                            // Only drop turns that actually contain non-inherited content so empty
                            // forked shells don't consume `num_turns`.
                            let mut dropped = 0usize;
                            while dropped < n_drop && !turn_order.is_empty() {
                                if let Some(dropped_tid) = turn_order.pop() {
                                    let mut had_content = false;
                                    if let Some(a) = turns_by_id.remove(&dropped_tid) {
                                        had_content = !a.ic_user_text.trim().is_empty()
                                            || !a.ic_items.is_empty()
                                            || !a.ri_user_text.trim().is_empty()
                                            || !a.ri_items.is_empty();
                                        let ptxt = if !a.ic_user_text.trim().is_empty() {
                                            a.ic_user_text
                                        } else {
                                            a.ri_user_text
                                        };
                                        // Only match by prompt+timestamp fallback when the rolled-back
                                        // rollout turn lacked a real native `turn_id` (`codex-turn-*`),
                                        // so resending an identical prompt within 15s under a real
                                        // native `turn_id` is never mistakenly dropped from history!
                                        if dropped_tid.starts_with("codex-turn-")
                                            && !ptxt.trim().is_empty()
                                        {
                                            rolled_back_prompts.push((a.started_at, ptxt));
                                        }
                                    }
                                    rolled_back_turn_ids.insert(dropped_tid.clone());
                                    turn_usages.remove(&dropped_tid);
                                    if active_turn_id.as_deref() == Some(dropped_tid.as_str()) {
                                        active_turn_id = turn_order.last().cloned();
                                        active_turn_open = false;
                                    }
                                    if had_content {
                                        dropped += 1;
                                    }
                                }
                            }
                        }
                        "token_count" => {
                            if let Some(info) = payload.get("info")
                                && !info.is_null()
                            {
                                if let Some(w) = info
                                    .get("model_context_window")
                                    .and_then(Value::as_u64)
                                    .filter(|&w| w > 0)
                                {
                                    current_max_ctx = w;
                                }
                                if let Some(ref tid_s) = active_turn_id
                                    && !turn_usages.contains_key(tid_s)
                                    && let Some(last_u) = parse_codex_usage_obj(
                                        info.get("last_token_usage"),
                                        model.as_deref(),
                                        current_max_ctx,
                                    )
                                {
                                    let total_u = parse_codex_usage_obj(
                                        info.get("total_token_usage"),
                                        model.as_deref(),
                                        current_max_ctx,
                                    )
                                    .unwrap_or_else(|| last_u.clone());
                                    latest_context_usage = Some(last_u.clone());
                                    turn_usages.insert(tid_s.clone(), (total_u, last_u));
                                }
                            }
                        }
                        "item_completed" => {
                            let tid = payload
                                .get("turn_id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(ToOwned::to_owned)
                                .or_else(|| active_turn_id.clone())
                                .unwrap_or_else(|| {
                                    synthetic_turn_seq += 1;
                                    let s = format!("codex-turn-{synthetic_turn_seq}");
                                    active_turn_id = Some(s.clone());
                                    s
                                });
                            let i_start = ts_from_epoch_opt(
                                None,
                                payload.get("started_at_ms").and_then(Value::as_i64),
                            )
                            .unwrap_or(rec_ts);
                            let i_end = ts_from_epoch_opt(
                                None,
                                payload.get("completed_at_ms").and_then(Value::as_i64),
                            )
                            .unwrap_or(rec_ts);
                            ensure_acc(&tid, rec_ord, i_end, &mut turn_order, &mut turns_by_id);

                            if let Some(item_val) = payload.get("item") {
                                let fallback_id = format!("ic:{record_seq}");
                                let conv = convert_structured_codex_item(
                                    cfg,
                                    "",
                                    &fallback_id,
                                    item_val,
                                    i_start,
                                    i_end,
                                    policy,
                                    already_claimed_children,
                                    expected_uid,
                                );
                                if cwd.is_none() && conv.inferred_cwd.is_some() {
                                    cwd = conv.inferred_cwd;
                                }
                                if model.is_none() && conv.inferred_model.is_some() {
                                    model = conv.inferred_model;
                                }
                                for p in conv.referenced_paths {
                                    referenced_paths.insert(p);
                                }
                                merge_prs(&mut pull_requests, conv.pull_requests);

                                let acc = turns_by_id.get_mut(&tid).expect("ensured");
                                acc.has_item_completed = true;
                                if let Some((uid, utext, uatts)) = conv.user_prompt {
                                    if utext
                                        .trim_start()
                                        .starts_with("<EXTERNAL SESSION IMPORTED>")
                                    {
                                        is_external_mirror = true;
                                    }
                                    if acc.ic_user_key.is_none() {
                                        acc.ic_user_key = Some(uid);
                                        acc.ic_user_text = utext;
                                        acc.ic_user_atts = uatts;
                                    } else if acc.ic_user_key.as_deref() != Some(uid.as_str())
                                        && (!utext.trim().is_empty() || !uatts.is_empty())
                                    {
                                        // M7: Mid-turn user messages become native user messages with intent `steer`.
                                        acc.ic_items.push(PendingTurnItem::Ready(
                                            CanonicalItem::SteeringUserMessage {
                                                native_key: uid,
                                                text: utext,
                                                attachments: uatts,
                                                started_at: i_start,
                                                completed_at: i_end,
                                            },
                                        ));
                                    }
                                }
                                acc.ic_items.extend(conv.items);
                            }
                        }
                        _ => {}
                    }
                }
                "response_item" => {
                    let inherited = v
                        .pointer("/metadata/inherited_user_message")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if inherited {
                        continue;
                    }

                    let passthru_tid = payload
                        .pointer("/internal_chat_message_metadata_passthrough/turn_id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned);
                    let ptype = payload.get("type").and_then(Value::as_str).unwrap_or("");

                    if ptype == "message" {
                        let role = payload.get("role").and_then(Value::as_str).unwrap_or("");
                        if role == "developer" || role == "system" {
                            continue;
                        }
                        let item_id = payload
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned)
                            .unwrap_or_else(|| format!("ri-msg-{record_seq}"));
                        let (msg_text, msg_atts, paths) =
                            extract_response_message_parts(cfg, payload, &item_id, expected_uid);
                        for p in paths {
                            referenced_paths.insert(p);
                        }

                        if role == "user" {
                            if msg_atts.is_empty() && is_codex_injected_user_preamble(&msg_text) {
                                continue;
                            }
                            if msg_text
                                .trim_start()
                                .starts_with("<EXTERNAL SESSION IMPORTED>")
                            {
                                is_external_mirror = true;
                            }

                            let tid = if let Some(pt) = passthru_tid {
                                active_turn_id = Some(pt.clone());
                                pt
                            } else if let Some(ref cur) = active_turn_id
                                && (active_turn_open
                                    || turns_by_id.get(cur).is_some_and(|a| {
                                        a.ri_user_key.is_none() && a.ri_items.is_empty()
                                    }))
                            {
                                cur.clone()
                            } else {
                                synthetic_turn_seq += 1;
                                let next_id = format!("codex-turn-{synthetic_turn_seq}");
                                active_turn_id = Some(next_id.clone());
                                next_id
                            };
                            ensure_acc(&tid, rec_ord, rec_ts, &mut turn_order, &mut turns_by_id);
                            let acc = turns_by_id.get_mut(&tid).expect("ensured");
                            if acc.ri_user_key.is_none() {
                                acc.ri_user_key = Some(item_id);
                                acc.ri_user_text = msg_text;
                                acc.ri_user_atts = msg_atts;
                            } else if acc.ri_user_key.as_deref() != Some(item_id.as_str())
                                && (!msg_text.trim().is_empty() || !msg_atts.is_empty())
                            {
                                acc.ri_items.push(PendingTurnItem::Ready(
                                    CanonicalItem::SteeringUserMessage {
                                        native_key: item_id,
                                        text: msg_text,
                                        attachments: msg_atts,
                                        started_at: rec_ts,
                                        completed_at: rec_ts,
                                    },
                                ));
                            }
                        } else if role == "assistant" && !msg_text.trim().is_empty() {
                            let tid = passthru_tid
                                .or_else(|| active_turn_id.clone())
                                .unwrap_or_else(|| {
                                    synthetic_turn_seq += 1;
                                    let next_id = format!("codex-turn-{synthetic_turn_seq}");
                                    active_turn_id = Some(next_id.clone());
                                    next_id
                                });
                            ensure_acc(&tid, rec_ord, rec_ts, &mut turn_order, &mut turns_by_id);
                            extract_prs_from_text(&msg_text, rec_ts, &mut pull_requests);
                            last_agent_message = Some(msg_text.clone());
                            turns_by_id.get_mut(&tid).expect("ensured").ri_items.push(
                                PendingTurnItem::Ready(CanonicalItem::AssistantMessage {
                                    native_key: item_id,
                                    text: msg_text,
                                    attachments: msg_atts,
                                    started_at: rec_ts,
                                    completed_at: rec_ts,
                                }),
                            );
                        }
                    } else {
                        let tid = passthru_tid
                            .or_else(|| active_turn_id.clone())
                            .unwrap_or_else(|| {
                                synthetic_turn_seq += 1;
                                let next_id = format!("codex-turn-{synthetic_turn_seq}");
                                active_turn_id = Some(next_id.clone());
                                next_id
                            });
                        ensure_acc(&tid, rec_ord, rec_ts, &mut turn_order, &mut turns_by_id);

                        match ptype {
                            "agent_message" => {
                                let text = extract_response_message_text(payload);
                                if !text.trim().is_empty() {
                                    let item_id = payload
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.is_empty())
                                        .map(ToOwned::to_owned)
                                        .unwrap_or_else(|| format!("ri-agent-{record_seq}"));
                                    extract_prs_from_text(&text, rec_ts, &mut pull_requests);
                                    last_agent_message = Some(text.clone());
                                    turns_by_id.get_mut(&tid).expect("ensured").ri_items.push(
                                        PendingTurnItem::Ready(CanonicalItem::AssistantMessage {
                                            native_key: item_id,
                                            text,
                                            attachments: Vec::new(),
                                            started_at: rec_ts,
                                            completed_at: rec_ts,
                                        }),
                                    );
                                }
                            }
                            "reasoning" => {
                                let mut parts = Vec::new();
                                for k in ["summary", "content"] {
                                    if let Some(arr) = payload.get(k).and_then(Value::as_array) {
                                        for el in arr {
                                            if let Some(s) = el
                                                .as_str()
                                                .or_else(|| el.get("text").and_then(Value::as_str))
                                                && !s.trim().is_empty()
                                            {
                                                parts.push(s.to_string());
                                            }
                                        }
                                    }
                                }
                                let text = parts.join("\n\n");
                                if !text.trim().is_empty() {
                                    let item_id = payload
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.is_empty())
                                        .map(ToOwned::to_owned)
                                        .unwrap_or_else(|| format!("ri-rsn-{record_seq}"));
                                    turns_by_id.get_mut(&tid).expect("ensured").ri_items.push(
                                        PendingTurnItem::Ready(CanonicalItem::Reasoning {
                                            native_key: item_id,
                                            text,
                                            started_at: rec_ts,
                                            completed_at: rec_ts,
                                        }),
                                    );
                                }
                            }
                            "function_call" => {
                                let fn_name = payload
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("tool");
                                let call_id = payload
                                    .get("call_id")
                                    .or_else(|| payload.get("id"))
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                    .map(ToOwned::to_owned)
                                    .unwrap_or_else(|| format!("ri-fn-{record_seq}"));
                                let args_val = payload
                                    .get("arguments")
                                    .and_then(Value::as_str)
                                    .and_then(|s| serde_json::from_str::<Value>(s).ok())
                                    .or_else(|| payload.get("arguments").cloned())
                                    .unwrap_or_else(|| json!({}));
                                let out_val = call_outputs.get(&call_id);
                                let (built_items, is_supplemental) = convert_classic_function_call(
                                    cfg,
                                    fn_name,
                                    &call_id,
                                    &args_val,
                                    out_val,
                                    rec_ts,
                                    policy,
                                    already_claimed_children,
                                    &mut referenced_paths,
                                    &mut pull_requests,
                                    expected_uid,
                                );
                                let acc = turns_by_id.get_mut(&tid).expect("ensured");
                                if is_supplemental {
                                    acc.supplemental_fn_items.extend(built_items.clone());
                                }
                                acc.ri_items.extend(built_items);
                            }
                            "custom_tool_call" => {
                                let tool_name = payload
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("custom_tool");
                                let call_id = payload
                                    .get("call_id")
                                    .or_else(|| payload.get("id"))
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                    .map(ToOwned::to_owned)
                                    .unwrap_or_else(|| format!("ri-ct-{record_seq}"));
                                let input_str =
                                    payload.get("input").and_then(Value::as_str).unwrap_or("");
                                let out_str =
                                    call_outputs.get(&call_id).map(flatten_tool_output_text);
                                let status = out_val_status(
                                    payload.get("status").and_then(Value::as_str),
                                    out_str.as_deref(),
                                );
                                let acc = turns_by_id.get_mut(&tid).expect("ensured");
                                if tool_name == "apply_patch" {
                                    let patches = parse_apply_patch_changes(
                                        &call_id, input_str, status, rec_ts,
                                    );
                                    acc.ri_items.extend(patches);
                                } else if tool_name == "exec" {
                                    if let Some(ref os) = out_str {
                                        extract_prs_from_text(os, rec_ts, &mut pull_requests);
                                    }
                                    acc.ri_items.push(PendingTurnItem::Ready(
                                        CanonicalItem::CommandExecution {
                                            native_key: call_id,
                                            command: input_str.to_string(),
                                            description: Some("Codex JS REPL (exec)".to_string()),
                                            output: out_str,
                                            attachments: Vec::new(),
                                            status,
                                            started_at: rec_ts,
                                            completed_at: rec_ts,
                                        },
                                    ));
                                } else {
                                    acc.ri_items.push(PendingTurnItem::Ready(
                                        CanonicalItem::DynamicTool {
                                            native_key: call_id,
                                            tool_name: tool_name.to_string(),
                                            input: json!({ "input": input_str }),
                                            output: out_str.map(Value::String),
                                            attachments: Vec::new(),
                                            status,
                                            started_at: rec_ts,
                                            completed_at: rec_ts,
                                        },
                                    ));
                                }
                            }
                            "web_search_call" => {
                                let item_id = payload
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                    .map(ToOwned::to_owned)
                                    .unwrap_or_else(|| format!("ri-ws-{record_seq}"));
                                let action = payload.get("action").cloned().unwrap_or(Value::Null);
                                let query =
                                    action.get("query").and_then(Value::as_str).unwrap_or("");
                                turns_by_id.get_mut(&tid).expect("ensured").ri_items.push(
                                    PendingTurnItem::Ready(CanonicalItem::WebSearch {
                                        native_key: item_id,
                                        tool_name: "web_search".to_string(),
                                        input: json!({ "query": query, "action": action }),
                                        output: None,
                                        attachments: Vec::new(),
                                        status: parse_item_status(
                                            payload.get("status").and_then(Value::as_str),
                                        ),
                                        started_at: rec_ts,
                                        completed_at: rec_ts,
                                    }),
                                );
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Any turn ID that survived or was re-opened in a later segment must not stay marked rolled back.
    for live_tid in turns_by_id.keys() {
        rolled_back_turn_ids.remove(live_tid);
    }

    let mut raw_turns = Vec::new();
    for tid in turn_order {
        if let Some(acc) = turns_by_id.remove(&tid)
            && let Some(rt) = acc.into_raw_turn()
        {
            raw_turns.push(rt);
        }
    }

    let created_at = first_ts.unwrap_or(fallback_mtime);
    let updated_at = last_ts.unwrap_or(created_at).max(created_at);

    Ok(ParsedRollout {
        cwd,
        originator,
        source,
        git_branch,
        model,
        reasoning_effort,
        service_tier,
        approval_policy,
        sandbox_policy,
        interaction_mode,
        created_at,
        updated_at,
        last_agent_message,
        is_external_mirror,
        turn_models,
        turn_usages,
        latest_context_usage,
        raw_turns,
        rolled_back_turn_ids,
        rolled_back_prompts,
        referenced_paths,
        pull_requests,
        warnings,
    })
}

fn pending_item_started_at(pi: &PendingTurnItem) -> DateTime<Utc> {
    match pi {
        PendingTurnItem::Ready(ci) => match ci {
            CanonicalItem::Reasoning { started_at, .. }
            | CanonicalItem::AssistantMessage { started_at, .. }
            | CanonicalItem::SteeringUserMessage { started_at, .. }
            | CanonicalItem::CommandExecution { started_at, .. }
            | CanonicalItem::FileChange { started_at, .. }
            | CanonicalItem::WebSearch { started_at, .. }
            | CanonicalItem::DynamicTool { started_at, .. }
            | CanonicalItem::TodoList { started_at, .. }
            | CanonicalItem::ProposedPlan { started_at, .. }
            | CanonicalItem::UserInputRequest { started_at, .. }
            | CanonicalItem::Compaction { started_at, .. }
            | CanonicalItem::Error { started_at, .. }
            | CanonicalItem::SystemNotice { started_at, .. } => *started_at,
            CanonicalItem::Subagent(sa) => sa.started_at,
        },
        PendingTurnItem::SubagentSpawn(req) => req.ts,
    }
}

fn extract_record_turn_id(rtype: &str, payload: &Value) -> Option<String> {
    match rtype {
        "event_msg" | "turn_context" | "token_usage_record" => payload
            .get("turn_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
        "response_item" => payload
            .pointer("/internal_chat_message_metadata_passthrough/turn_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn convert_classic_function_call(
    cfg: &CodexSourceConfig,
    fn_name: &str,
    call_id: &str,
    args_val: &Value,
    out_val: Option<&Value>,
    ts: DateTime<Utc>,
    policy: &SubagentParentPolicy<'_>,
    already_claimed_children: &mut HashSet<String>,
    referenced_paths: &mut BTreeSet<PathBuf>,
    pull_requests: &mut Vec<PullRequestRef>,
    expected_uid: Option<u32>,
) -> (Vec<PendingTurnItem>, bool) {
    let out_text = out_val.map(flatten_tool_output_text);
    let status = if out_val.is_none() {
        ItemStatus::Interrupted
    } else {
        parse_cli_tool_output_status(out_text.as_deref())
    };

    match fn_name {
        "shell" | "shell_command" | "exec_command" | "local_shell" | "container.exec" => {
            let cmd = if let Some(c) = args_val.get("cmd").and_then(Value::as_str) {
                c.to_string()
            } else {
                crate::codex::sqlite::extract_command_string(args_val.get("command"))
            };
            let clean_out = out_text.map(|s| unwrap_codex_exec_output(&s));
            if let Some(ref co) = clean_out {
                extract_prs_from_text(co, ts, pull_requests);
            }
            (
                vec![PendingTurnItem::Ready(CanonicalItem::CommandExecution {
                    native_key: call_id.to_string(),
                    command: cmd,
                    description: args_val
                        .get("workdir")
                        .or_else(|| args_val.get("cwd"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(|d| format!("cwd: {d}")),
                    output: clean_out,
                    attachments: Vec::new(),
                    status,
                    started_at: ts,
                    completed_at: ts,
                })],
                false,
            )
        }
        "apply_patch" => {
            let patch_str = args_val
                .get("patch")
                .or_else(|| args_val.get("input"))
                .and_then(Value::as_str)
                .or_else(|| args_val.as_str())
                .unwrap_or("");
            (
                parse_apply_patch_changes(call_id, patch_str, status, ts),
                false,
            )
        }
        "update_plan" => {
            let steps = extract_todo_steps(args_val);
            if steps.is_empty() {
                (Vec::new(), false)
            } else {
                (
                    vec![PendingTurnItem::Ready(CanonicalItem::TodoList {
                        native_key: call_id.to_string(),
                        steps,
                        started_at: ts,
                        completed_at: ts,
                    })],
                    true,
                )
            }
        }
        "request_user_input" | "request_user_input_async" | "ask_user_question" => {
            let answer_val = out_text
                .as_deref()
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .or_else(|| out_text.map(Value::String));
            (
                vec![PendingTurnItem::Ready(CanonicalItem::UserInputRequest {
                    native_key: call_id.to_string(),
                    questions: args_val
                        .get("questions")
                        .cloned()
                        .unwrap_or_else(|| args_val.clone()),
                    answer: answer_val,
                    started_at: ts,
                    completed_at: ts,
                })],
                true,
            )
        }
        "spawn_agent" => {
            let parsed_out = out_text
                .as_deref()
                .and_then(|s| serde_json::from_str::<Value>(s).ok());
            let cid = parsed_out
                .as_ref()
                .and_then(|v| {
                    v.get("agent_id")
                        .or_else(|| v.get("thread_id"))
                        .and_then(Value::as_str)
                })
                .map(ToOwned::to_owned)
                .or_else(|| {
                    policy
                        .known_children_for_parent
                        .iter()
                        .find(|c| {
                            !already_claimed_children.contains(*c)
                                && policy.can_claim_child(c, true)
                        })
                        .cloned()
                });
            if let Some(child_id) = cid
                && policy.can_claim_child(&child_id, true)
                && already_claimed_children.insert(child_id.clone())
            {
                return (
                    vec![PendingTurnItem::SubagentSpawn(SubagentSpawnRequest {
                        child_id,
                        tool_use_id: Some(call_id.to_string()),
                        prompt_hint: args_val
                            .get("message")
                            .or_else(|| args_val.get("prompt"))
                            .and_then(Value::as_str)
                            .map(ToOwned::to_owned),
                        model_hint: args_val
                            .get("model")
                            .and_then(Value::as_str)
                            .map(ToOwned::to_owned),
                        status_hint: status,
                        ts,
                    })],
                    true,
                );
            }
            (
                vec![PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                    native_key: call_id.to_string(),
                    tool_name: "spawn_agent".to_string(),
                    input: args_val.clone(),
                    output: out_text.map(Value::String),
                    attachments: Vec::new(),
                    status,
                    started_at: ts,
                    completed_at: ts,
                })],
                false,
            )
        }
        "view_image" => {
            let p = args_val.get("path").and_then(Value::as_str).unwrap_or("");
            if !p.is_empty() {
                referenced_paths.insert(PathBuf::from(p));
            }
            let mut atts = Vec::new();
            if !p.is_empty()
                && let Some(att) =
                    load_contained_local_image(cfg, format!("viewimg:{call_id}"), p, expected_uid)
            {
                atts.push(att);
            }
            (
                vec![PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                    native_key: call_id.to_string(),
                    tool_name: "view_image".to_string(),
                    input: args_val.clone(),
                    output: out_text.map(Value::String),
                    attachments: atts,
                    status,
                    started_at: ts,
                    completed_at: ts,
                })],
                false,
            )
        }
        other => (
            vec![PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                native_key: call_id.to_string(),
                tool_name: other.to_string(),
                input: args_val.clone(),
                output: out_text.map(Value::String),
                attachments: Vec::new(),
                status,
                started_at: ts,
                completed_at: ts,
            })],
            false,
        ),
    }
}

pub(crate) fn parse_apply_patch_changes(
    base_key: &str,
    patch: &str,
    status: ItemStatus,
    ts: DateTime<Utc>,
) -> Vec<PendingTurnItem> {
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
            current = Some(("edit".to_string(), p.trim().to_string(), Vec::new()));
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
        return vec![PendingTurnItem::Ready(CanonicalItem::FileChange {
            native_key: base_key.to_string(),
            file_name: "patch".to_string(),
            operation: map_file_change_op("update"),
            diff_str: patch.to_string(),
            status,
            started_at: ts,
            completed_at: ts,
        })];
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
            PendingTurnItem::Ready(CanonicalItem::FileChange {
                native_key: key,
                file_name: path,
                operation: op,
                diff_str: lines.join("\n"),
                status,
                started_at: ts,
                completed_at: ts,
            })
        })
        .collect()
}

fn parse_codex_usage_obj(
    val: Option<&Value>,
    model: Option<&str>,
    max_context_tokens: u64,
) -> Option<TokenUsage> {
    let obj = val?.as_object()?;
    let raw_input = obj.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
    let cached = obj
        .get("cached_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_write = obj
        .get("cache_write_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output = obj
        .get("output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning = obj
        .get("reasoning_output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if raw_input == 0 && output == 0 && cached == 0 {
        return None;
    }
    let uncached_input = raw_input.saturating_sub(cached).saturating_sub(cache_write);
    let models = model
        .filter(|m| is_real_codex_model(m))
        .map(|m| vec![m.to_string()])
        .unwrap_or_default();
    Some(TokenUsage {
        input_tokens: uncached_input,
        output_tokens: output,
        cached_input_tokens: cached,
        cache_creation_tokens: cache_write,
        reasoning_tokens: reasoning,
        max_context_tokens: if max_context_tokens > 0 {
            max_context_tokens
        } else {
            DEFAULT_CODEX_MAX_CONTEXT
        },
        models,
    })
}

fn extract_response_message_text(payload: &Value) -> String {
    if let Some(t) = payload.get("text").and_then(Value::as_str) {
        return t.to_string();
    }
    if let Some(arr) = payload.get("content").and_then(Value::as_array) {
        return arr
            .iter()
            .filter_map(|c| c.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
    }
    String::new()
}

fn extract_response_message_parts(
    cfg: &CodexSourceConfig,
    payload: &Value,
    item_id: &str,
    expected_uid: Option<u32>,
) -> (String, Vec<CanonicalAttachment>, Vec<PathBuf>) {
    let mut texts = Vec::new();
    let mut atts = Vec::new();
    let mut paths = Vec::new();
    if let Some(arr) = payload.get("content").and_then(Value::as_array) {
        for (idx, part) in arr.iter().enumerate() {
            let ct = part.get("type").and_then(Value::as_str).unwrap_or("");
            match ct {
                "input_text" | "output_text" | "text" | "Text" => {
                    if let Some(t) = part.get("text").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        texts.push(t.to_string());
                    }
                }
                "input_image" | "image" => {
                    let url = part
                        .get("image_url")
                        .or_else(|| part.get("url"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let slot = format!("ri:{item_id}:img:{idx}");
                    if let Some(att) = crate::codex::artifacts::decode_data_image_url(
                        slot,
                        url,
                        &format!("codex-image-{}", idx + 1),
                    ) {
                        atts.push(att);
                    } else if !url.is_empty() {
                        texts.push(format!("[Image: {url}]"));
                    }
                }
                _ => {
                    if let Some(t) = part.get("text").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        texts.push(t.to_string());
                    }
                }
            }
        }
    }
    let joined = texts.join("\n");
    collect_codex_attachment_paths_from_text(&joined, &cfg.codex_home, &mut paths);
    let _ = expected_uid;
    (joined, atts, paths)
}

fn flatten_tool_output_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr
            .iter()
            .filter_map(|el| {
                el.get("text")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
            })
            .collect::<Vec<_>>()
            .join("\n"),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn parse_cli_tool_output_status(out_text: Option<&str>) -> ItemStatus {
    let Some(s) = out_text else {
        return ItemStatus::Interrupted;
    };
    if let Ok(v) = serde_json::from_str::<Value>(s)
        && let Some(code) = v.pointer("/metadata/exit_code").and_then(Value::as_i64)
    {
        return if code == 0 {
            ItemStatus::Completed
        } else {
            ItemStatus::Failed
        };
    }
    if let Some(rest) = s
        .trim_start()
        .strip_prefix("Chunk ID:")
        .and_then(|r| r.split_once("Process exited with code "))
        .map(|(_, after)| after)
        .or_else(|| s.trim_start().strip_prefix("Exit code: "))
    {
        let digits: String = rest
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '-')
            .collect();
        if let Ok(code) = digits.parse::<i64>()
            && code != 0
        {
            return ItemStatus::Failed;
        }
    }
    ItemStatus::Completed
}

fn out_val_status(raw_status: Option<&str>, out_text: Option<&str>) -> ItemStatus {
    let base = parse_item_status(raw_status);
    if base != ItemStatus::Completed {
        return base;
    }
    if out_text.is_none() {
        return ItemStatus::Interrupted;
    }
    parse_cli_tool_output_status(out_text)
}

fn unwrap_codex_exec_output(raw: &str) -> String {
    if let Ok(v) = serde_json::from_str::<Value>(raw)
        && let Some(out) = v.get("output").and_then(Value::as_str)
    {
        return out.to_string();
    }
    if let Some((_, after)) = raw.split_once("\nOutput:\n") {
        return after.to_string();
    }
    raw.to_string()
}

fn json_or_str_to_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn parse_rfc3339(s: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(s)
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}
