use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::model::{
    AttachmentKind, ContentSha256, NativeSessionId, SourceKind, T3AttachmentId, T3AttemptId,
    T3MessageId, T3NodeId, T3PlanId, T3ProjectId, T3ProviderSessionId, T3ProviderThreadId,
    T3ProviderTurnId, T3RunId, T3SubagentId, T3ThreadId, T3TurnItemId,
};

pub const IMPORTER_PREFIX: &str = "t3-importer:v1:";
pub const RUN_ORDINAL_STRIDE: i64 = 1_000_000;

/// Fixed UUIDv5 namespace for deterministic T3-regex-compliant attachment UUIDs.
const ATTACHMENT_NAMESPACE: Uuid = Uuid::from_bytes([
    0x74, 0x33, 0x69, 0x6d, 0x70, 0x6f, 0x72, 0x74, 0x65, 0x72, 0x2d, 0x76, 0x31, 0x21, 0x00, 0x01,
]);

pub fn is_importer_id(id: &str) -> bool {
    id.starts_with(IMPORTER_PREFIX)
}

pub fn importer_thread_driver(id: &str) -> Option<&'static str> {
    let rest = id
        .strip_prefix("t3-importer:v1:thread:")
        .or_else(|| id.strip_prefix("t3-importer:v1:subagent-thread:"))?;
    let slug = rest.split(':').next()?;
    match slug {
        "claude" => Some(SourceKind::ClaudeCode.t3_driver()),
        "codex" => Some(SourceKind::Codex.t3_driver()),
        "opencode" => Some(SourceKind::OpenCode.t3_driver()),
        "antigravity" => Some(SourceKind::Antigravity.t3_driver()),
        "grok-build" => Some(SourceKind::GrokBuild.t3_driver()),
        "cursor" => Some(SourceKind::Cursor.t3_driver()),
        _ => None,
    }
}

pub fn sha256_bytes(bytes: &[u8]) -> ContentSha256 {
    let digest = Sha256::digest(bytes);
    ContentSha256::new(hex::encode(digest)).expect("hex sha256 is non-empty")
}

pub fn sha256_short(input: &str) -> String {
    let digest = Sha256::digest(input.as_bytes());
    hex::encode(&digest[..12])
}

pub fn project_id(canonical_workspace_root: &str) -> T3ProjectId {
    T3ProjectId::new(format!(
        "{IMPORTER_PREFIX}project:{}",
        sha256_short(canonical_workspace_root)
    ))
    .expect("non-empty")
}

pub fn thread_id(source: SourceKind, native_id: &NativeSessionId) -> T3ThreadId {
    T3ThreadId::new(format!(
        "{IMPORTER_PREFIX}thread:{}:{}",
        source.slug(),
        sanitize_segment(native_id.as_str())
    ))
    .expect("non-empty")
}

pub fn subagent_thread_id(
    source: SourceKind,
    parent_native_id: &NativeSessionId,
    agent_id: &str,
) -> T3ThreadId {
    T3ThreadId::new(format!(
        "{IMPORTER_PREFIX}subagent-thread:{}:{}:{}",
        source.slug(),
        sanitize_segment(parent_native_id.as_str()),
        sanitize_segment(agent_id)
    ))
    .expect("non-empty")
}

pub fn provider_session_id(source: SourceKind, thread_id: &T3ThreadId) -> T3ProviderSessionId {
    T3ProviderSessionId::new(format!(
        "{IMPORTER_PREFIX}provider-session:{}:{}",
        source.t3_driver(),
        sha256_short(thread_id.as_str())
    ))
    .expect("non-empty")
}

pub fn provider_thread_id(source: SourceKind, native_id: &NativeSessionId) -> T3ProviderThreadId {
    T3ProviderThreadId::new(format!(
        "{IMPORTER_PREFIX}provider-thread:{}:{}",
        source.t3_driver(),
        sanitize_segment(native_id.as_str())
    ))
    .expect("non-empty")
}

pub fn subagent_provider_thread_id(
    source: SourceKind,
    subagent_tid: &T3ThreadId,
) -> T3ProviderThreadId {
    T3ProviderThreadId::new(format!(
        "{IMPORTER_PREFIX}provider-thread:{}:subagent:{}",
        source.t3_driver(),
        sha256_short(subagent_tid.as_str())
    ))
    .expect("non-empty")
}

pub fn run_id(thread_id: &T3ThreadId, turn_ordinal: u32, native_turn_key: &str) -> T3RunId {
    T3RunId::new(format!(
        "{IMPORTER_PREFIX}run:{}:{}:{}",
        sha256_short(thread_id.as_str()),
        turn_ordinal,
        sha256_short(native_turn_key)
    ))
    .expect("non-empty")
}

pub fn attempt_id(run_id: &T3RunId) -> T3AttemptId {
    T3AttemptId::new(format!(
        "{IMPORTER_PREFIX}attempt:{}",
        sha256_short(run_id.as_str())
    ))
    .expect("non-empty")
}

pub fn provider_turn_id(run_id: &T3RunId) -> T3ProviderTurnId {
    T3ProviderTurnId::new(format!(
        "{IMPORTER_PREFIX}provider-turn:{}",
        sha256_short(run_id.as_str())
    ))
    .expect("non-empty")
}

pub fn root_node_id(run_id: &T3RunId) -> T3NodeId {
    T3NodeId::new(format!(
        "{IMPORTER_PREFIX}node:{}:root",
        sha256_short(run_id.as_str())
    ))
    .expect("non-empty")
}

pub fn item_node_id(run_id: &T3RunId, item_key: &str) -> T3NodeId {
    T3NodeId::new(format!(
        "{IMPORTER_PREFIX}node:{}:{}",
        sha256_short(run_id.as_str()),
        sha256_short(item_key)
    ))
    .expect("non-empty")
}

pub fn message_id(thread_id: &T3ThreadId, role: &str, key: &str) -> T3MessageId {
    T3MessageId::new(format!(
        "{IMPORTER_PREFIX}msg:{}:{}:{}",
        sha256_short(thread_id.as_str()),
        role,
        sha256_short(key)
    ))
    .expect("non-empty")
}

pub fn turn_item_id(thread_id: &T3ThreadId, item_key: &str) -> T3TurnItemId {
    T3TurnItemId::new(format!(
        "{IMPORTER_PREFIX}item:{}:{}",
        sha256_short(thread_id.as_str()),
        sha256_short(item_key)
    ))
    .expect("non-empty")
}

pub fn plan_id(thread_id: &T3ThreadId, item_key: &str) -> T3PlanId {
    T3PlanId::new(format!(
        "{IMPORTER_PREFIX}plan:{}:{}",
        sha256_short(thread_id.as_str()),
        sha256_short(item_key)
    ))
    .expect("non-empty")
}

pub fn subagent_id(thread_id: &T3ThreadId, native_agent_id: &str) -> T3SubagentId {
    T3SubagentId::new(format!(
        "{IMPORTER_PREFIX}subagent:{}:{}",
        sha256_short(thread_id.as_str()),
        sanitize_segment(native_agent_id)
    ))
    .expect("non-empty")
}

pub fn event_id(kind: &str, stream_id: &str, suffix: &str) -> String {
    format!(
        "{IMPORTER_PREFIX}event:{}:{}:{}",
        kind,
        sha256_short(stream_id),
        suffix
    )
}

pub fn run_item_ordinal(run_ordinal: u32, seq_within_run: u32) -> i64 {
    debug_assert!(seq_within_run > 0 && (seq_within_run as i64) < RUN_ORDINAL_STRIDE);
    (run_ordinal as i64) * RUN_ORDINAL_STRIDE + (seq_within_run as i64)
}

/// Normalizes a thread identifier into a lowercase alphanumeric/underscore/dash prefix segment
/// (up to 80 bytes, avoiding bare `"pending"`) suitable for attachment filenames.
pub fn safe_thread_attachment_segment(thread_id: &str) -> String {
    let mut out = String::with_capacity(thread_id.len().min(80));
    let mut prev_dash = false;
    for ch in thread_id.chars() {
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= 80 {
            break;
        }
    }
    let trimmed = out.trim_matches(|c| c == '-' || c == '_');
    if trimmed.is_empty() {
        "thread".to_string()
    } else if trimmed == "pending" {
        "_pending".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Produces a deterministic UUIDv5-backed attachment ID `<thread-slug>-<uuid>[-<ext>]` accepted
/// by T3 Code's attachment filename validator.
pub fn deterministic_attachment_id(
    thread_id: &T3ThreadId,
    sha256: &ContentSha256,
    slot_key: &str,
    kind: AttachmentKind,
    ext: Option<&str>,
) -> T3AttachmentId {
    let seg = safe_thread_attachment_segment(thread_id.as_str());
    let seed = format!("{}:{}:{}", thread_id.as_str(), sha256.as_str(), slot_key);
    let uuid = Uuid::new_v5(&ATTACHMENT_NAMESPACE, seed.as_bytes());
    let clean_ext = ext
        .map(|e| {
            e.trim_start_matches('.')
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .take(10)
                .collect::<String>()
                .to_ascii_lowercase()
        })
        .filter(|e| !e.is_empty());

    let raw = match (kind, clean_ext) {
        (AttachmentKind::File, Some(e)) => format!("{seg}-{uuid}-{e}"),
        _ => format!("{seg}-{uuid}"),
    };
    T3AttachmentId::new(raw).expect("non-empty")
}

pub fn infer_extension(kind: AttachmentKind, mime_type: &str, file_name: &str) -> String {
    let lower_mime = mime_type.to_ascii_lowercase();
    let by_mime = match lower_mime.as_str() {
        "image/png" => Some("png"),
        "image/jpeg" | "image/jpg" => Some("jpg"),
        "image/gif" => Some("gif"),
        "image/webp" => Some("webp"),
        "image/svg+xml" => Some("svg"),
        "application/pdf" => Some("pdf"),
        "text/plain" => Some("txt"),
        "text/markdown" => Some("md"),
        "text/html" => Some("html"),
        "application/json" => Some("json"),
        _ => None,
    };
    if let Some(ext) = by_mime {
        return ext.to_string();
    }
    if let Some((_, ext)) = file_name.rsplit_once('.') {
        let clean: String = ext
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(10)
            .collect::<String>()
            .to_ascii_lowercase();
        if !clean.is_empty() {
            return clean;
        }
    }
    match kind {
        AttachmentKind::Image => "png".to_string(),
        AttachmentKind::File => "bin".to_string(),
    }
}

pub fn attachment_disk_filename(
    attachment_id: &T3AttachmentId,
    kind: AttachmentKind,
    mime_type: &str,
    file_name: &str,
) -> String {
    let ext = infer_extension(kind, mime_type, file_name);
    format!("{}.{ext}", attachment_id.as_str())
}

fn sanitize_segment(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "unknown".to_string()
    } else {
        cleaned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_attachment_id_matches_t3_regex_shape() {
        let tid = thread_id(
            SourceKind::ClaudeCode,
            &NativeSessionId::new("276ee67e-5892-4552-9135-12364b5c131c").unwrap(),
        );
        let hash = sha256_bytes(b"hello png");
        let img_id =
            deterministic_attachment_id(&tid, &hash, "u1:img0", AttachmentKind::Image, Some("png"));
        let img_id_again =
            deterministic_attachment_id(&tid, &hash, "u1:img0", AttachmentKind::Image, Some("png"));
        assert_eq!(img_id, img_id_again);
        let parts: Vec<&str> = img_id.as_str().split('-').collect();
        // Last 5 dash-separated parts form the UUIDv5
        let uuid_str = parts[parts.len() - 5..].join("-");
        assert!(Uuid::parse_str(&uuid_str).is_ok());

        let file_id =
            deterministic_attachment_id(&tid, &hash, "u1:doc0", AttachmentKind::File, Some("pdf"));
        assert!(file_id.as_str().ends_with("-pdf"));
    }

    #[test]
    fn ordinals_are_banded_per_run() {
        assert_eq!(run_item_ordinal(1, 1), 1_000_001);
        assert_eq!(run_item_ordinal(2, 42), 2_000_042);
    }

    #[test]
    fn importer_ownership_prefix_is_consistent() {
        let tid = thread_id(
            SourceKind::ClaudeCode,
            &NativeSessionId::new("abc-123").unwrap(),
        );
        let rid = run_id(&tid, 1, "turn-uuid");
        assert!(is_importer_id(tid.as_str()));
        assert!(is_importer_id(rid.as_str()));
        assert!(!is_importer_id("run:thread:abc:ordinal:1"));
    }
}
