use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde_json::Value;

use crate::claude::artifacts::{is_sensitive_env_entry, is_valid_t3_mcp_name};
use crate::claude::path_guard::{
    has_no_symlink_chain, is_regular_non_symlink_dir, is_regular_non_symlink_file,
    resolve_contained_regular_file_anchored,
};
use crate::id::sha256_bytes;
use crate::model::{
    AttachmentKind, CanonicalAttachment, CanonicalMcpServer, CanonicalProjectSettings,
    CanonicalSidecarArtifact, McpEnvEntry, McpTransport, ModelOption, ModelSelection, RuntimeMode,
    SidecarKind, SourceKind,
};
use crate::opencode::OpenCodeSourceConfig;

pub const DEFAULT_OPENCODE_MODEL: &str = "opencode/big-pickle";
const MAX_INLINE_ATTACHMENT_BYTES: u64 = 20 * 1024 * 1024;
const MAX_HYDRATED_TOOL_OUTPUT_BYTES: u64 = 256 * 1024;
const MAX_SIDECAR_FILE_BYTES: u64 = 32 * 1024 * 1024;

pub(crate) fn contains_opencode_template(raw: &str) -> bool {
    raw.contains("{env:") || raw.contains("{file:")
}

pub(crate) fn has_unresolved_opencode_placeholder(raw: &str) -> bool {
    let t = raw.trim();
    t.is_empty()
        || t.eq_ignore_ascii_case("<synthetic>")
        || t.eq_ignore_ascii_case("synthetic")
        || contains_opencode_template(t)
}

/// Canonicalizes an OpenCode `(providerID, modelID)` pair into T3 Code's required
/// `"<providerID>/<modelID>"` format (`/` at index `> 0` and `< len - 1`), rejecting empty,
/// `<synthetic>`, and unresolved `{env:...}` / `{file:...}` config templates.
///
/// Note (`L13`): when `provider_id` is explicitly present (e.g. `providerID = "openrouter"`,
/// `modelID = "openrouter/auto"`), `modelID` is always the provider-local model identifier and
/// must NEVER have a matching `{providerID}/` prefix stripped.
pub(crate) fn format_opencode_model(
    provider_id: Option<&str>,
    model_id: Option<&str>,
) -> Option<String> {
    let clean_model = model_id
        .map(str::trim)
        .filter(|m| !has_unresolved_opencode_placeholder(m))?;
    let clean_provider = provider_id
        .map(str::trim)
        .filter(|p| !has_unresolved_opencode_placeholder(p) && !p.contains('/'));

    let combined = match clean_provider {
        Some(p) => format!("{p}/{clean_model}"),
        None => {
            if is_valid_t3_opencode_model_slug(clean_model) {
                clean_model.to_string()
            } else {
                format!("opencode/{clean_model}")
            }
        }
    };

    is_valid_t3_opencode_model_slug(&combined).then_some(combined)
}

pub(crate) fn is_valid_t3_opencode_model_slug(slug: &str) -> bool {
    let t = slug.trim();
    if t.is_empty()
        || t != slug
        || has_unresolved_opencode_placeholder(t)
        || t.chars().any(char::is_control)
    {
        return false;
    }
    matches!(t.find('/'), Some(idx) if idx > 0 && idx + 1 < t.len())
}

pub(crate) fn make_opencode_model_selection(model: &str, variant: Option<&str>) -> ModelSelection {
    let canonical_model = if is_valid_t3_opencode_model_slug(model) {
        model.to_string()
    } else {
        format_opencode_model(None, Some(model))
            .unwrap_or_else(|| DEFAULT_OPENCODE_MODEL.to_string())
    };
    let mut options = Vec::new();
    if let Some(v) = variant.map(str::trim)
        && !v.is_empty()
        && v != "default"
        && v != "t3:default"
        && !has_unresolved_opencode_placeholder(v)
    {
        options.push(ModelOption {
            id: "variant".to_string(),
            value: Value::String(v.to_string()),
        });
    }
    ModelSelection {
        instance_id: SourceKind::OpenCode.t3_driver().to_string(),
        model: canonical_model,
        options,
    }
}

/// Decodes an inline OpenCode attachment (`user.files[*]` or `part` `type == "file"`).
///
/// Security invariant (`B1` / `H2` containment):
/// - `data` holds inline base64 (for JPEGs, raw base64 begins with `/9j/`, so leading `/` must
///   NEVER be rejected on `data`!) or a `data:<mime>;base64,...` URI.
/// - `uri` / `url` is only accepted when it is an inline `data:<mime>;base64,...` URI; external
///   `file://`, `http(s)://`, and filesystem paths are strictly refused without touching disk.
pub(crate) fn decode_opencode_inline_attachment(
    slot_key: String,
    val: &Value,
    default_name: &str,
    warnings: &mut Vec<String>,
) -> Option<CanonicalAttachment> {
    let raw_name = val
        .get("name")
        .or_else(|| val.get("filename"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let mut clean_name = raw_name
        .and_then(|n| {
            Path::new(n)
                .file_name()
                .map(|f| f.to_string_lossy().to_string())
        })
        .filter(|s| !s.is_empty());

    let explicit_mime = val
        .get("mime")
        .or_else(|| val.get("mediaType"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let inline_data = val
        .get("data")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let (data_url_mime, raw_b64) = if let Some(d) = inline_data {
        if let Some(rest) = d.strip_prefix("data:") {
            let (m, pname, body) =
                parse_rfc2397_data_url(rest, &slot_key, "`data:` attachment", warnings)?;
            if clean_name.is_none() {
                clean_name = pname;
            }
            (m, body)
        } else if d.starts_with("file://") || d.starts_with("http://") || d.starts_with("https://")
        {
            warnings.push(format!(
                "skipped external URI OpenCode attachment `{slot_key}`"
            ));
            return None;
        } else {
            (None, d)
        }
    } else {
        let uri_candidate = val
            .get("uri")
            .and_then(Value::as_str)
            .or_else(|| val.get("url").and_then(Value::as_str))?
            .trim();
        let Some(rest) = uri_candidate.strip_prefix("data:") else {
            if !uri_candidate.is_empty() {
                warnings.push(format!(
                    "skipped external URI/path OpenCode attachment `{slot_key}`"
                ));
            }
            return None;
        };
        let (m, pname, body) =
            parse_rfc2397_data_url(rest, &slot_key, "`data:` URI attachment", warnings)?;
        if clean_name.is_none() {
            clean_name = pname;
        }
        (m, body)
    };

    let cleaned_b64: String = raw_b64
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if cleaned_b64.is_empty()
        || cleaned_b64.len() as u64 > (MAX_INLINE_ATTACHMENT_BYTES * 4 / 3) + 64
    {
        warnings.push(format!(
            "skipped empty or oversized OpenCode inline attachment `{slot_key}`"
        ));
        return None;
    }
    let unpadded = cleaned_b64.trim_end_matches('=').as_bytes();
    let bytes = match BASE64_STANDARD
        .decode(cleaned_b64.as_bytes())
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(unpadded))
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(cleaned_b64.as_bytes()))
        .or_else(|_| base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(unpadded))
    {
        Ok(b) => b,
        Err(err) => {
            warnings.push(format!(
                "failed to decode base64 OpenCode attachment `{slot_key}`: {err}"
            ));
            return None;
        }
    };
    if bytes.is_empty() || bytes.len() as u64 > MAX_INLINE_ATTACHMENT_BYTES {
        warnings.push(format!(
            "skipped empty or oversized decoded OpenCode attachment `{slot_key}`"
        ));
        return None;
    }

    let mime_type = explicit_mime
        .map(ToOwned::to_owned)
        .or(data_url_mime)
        .unwrap_or_else(|| infer_mime_from_bytes(&bytes));
    let kind = if mime_type.starts_with("image/") || is_image_magic(&bytes) {
        AttachmentKind::Image
    } else {
        AttachmentKind::File
    };
    let name = clean_name.unwrap_or_else(|| {
        let ext = ext_for_mime(&mime_type);
        format!("{default_name}.{ext}")
    });
    let sha256 = sha256_bytes(&bytes);
    Some(CanonicalAttachment {
        slot_key,
        kind,
        name,
        mime_type,
        bytes,
        sha256,
    })
}

fn parse_rfc2397_data_url<'a>(
    rest: &'a str,
    slot_key: &str,
    label: &str,
    warnings: &mut Vec<String>,
) -> Option<(Option<String>, Option<String>, &'a str)> {
    let Some((meta, body)) = rest.split_once(',') else {
        warnings.push(format!("skipped malformed OpenCode {label} `{slot_key}`"));
        return None;
    };
    let segments: Vec<&str> = meta.split(';').map(str::trim).collect();
    if !segments
        .last()
        .is_some_and(|last| last.eq_ignore_ascii_case("base64"))
    {
        warnings.push(format!("skipped non-base64 OpenCode {label} `{slot_key}`"));
        return None;
    }
    let mut parsed_mime: Option<String> = None;
    let mut parsed_param_name: Option<String> = None;
    for (idx, seg) in segments[..segments.len() - 1].iter().enumerate() {
        if idx == 0 && !seg.is_empty() && !seg.contains('=') {
            parsed_mime = Some((*seg).to_string());
        } else if let Some((k, v)) = seg.split_once('=')
            && (k.trim().eq_ignore_ascii_case("name") || k.trim().eq_ignore_ascii_case("filename"))
        {
            let unquoted = v.trim().trim_matches('"');
            if let Some(fname) = Path::new(unquoted)
                .file_name()
                .map(|f| f.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
            {
                parsed_param_name = Some(fname);
            }
        }
    }
    Some((parsed_mime, parsed_param_name, body))
}

fn is_image_magic(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x89PNG\r\n\x1a\n")
        || bytes.starts_with(b"\xff\xd8\xff")
        || bytes.starts_with(b"GIF87a")
        || bytes.starts_with(b"GIF89a")
        || (bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP")
}

fn infer_mime_from_bytes(bytes: &[u8]) -> String {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png".to_string()
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        "image/jpeg".to_string()
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        "image/gif".to_string()
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp".to_string()
    } else if bytes.starts_with(b"%PDF-") {
        "application/pdf".to_string()
    } else {
        "application/octet-stream".to_string()
    }
}

fn ext_for_mime(mime: &str) -> &'static str {
    match mime {
        "image/png" => "png",
        "image/jpeg" | "image/jpg" => "jpg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        "image/svg+xml" => "svg",
        "application/pdf" => "pdf",
        "text/plain" => "txt",
        "text/markdown" => "md",
        "application/json" => "json",
        _ => "bin",
    }
}

/// Reads up to 256 KB from an externalized OpenCode tool output file ONLY if `raw_path` resolves
/// to a non-symlink regular file strictly contained inside `<data_dir>/tool-output` with matching UID.
pub(crate) fn read_contained_tool_output(
    cfg: &OpenCodeSourceConfig,
    raw_path: &str,
    expected_uid: Option<u32>,
) -> Option<(PathBuf, String)> {
    let candidate = Path::new(raw_path.trim());
    let allowed_root = cfg.tool_output_dir();
    let canon = resolve_contained_regular_file_anchored(
        Some(&cfg.data_dir),
        candidate,
        &allowed_root,
        expected_uid,
    )?;
    let text = read_capped_utf8(&canon, MAX_HYDRATED_TOOL_OUTPUT_BYTES)?;
    Some((canon, text))
}

/// Reads up to 256 KB from an OpenCode background shell log `<data_dir>/shell/<project_id>/<shell_id>.out`
/// ONLY when strictly contained inside `<data_dir>/shell` with zero symlinks and matching UID.
pub(crate) fn read_contained_shell_log(
    cfg: &OpenCodeSourceConfig,
    project_id: &str,
    shell_id: &str,
    expected_uid: Option<u32>,
) -> Option<String> {
    if project_id.is_empty()
        || shell_id.is_empty()
        || project_id.contains('/')
        || project_id.contains('\\')
        || project_id == "."
        || project_id == ".."
        || shell_id.contains('/')
        || shell_id.contains('\\')
        || shell_id == "."
        || shell_id == ".."
    {
        return None;
    }
    let shell_root = cfg.shell_dir();
    let candidate = shell_root.join(project_id).join(format!("{shell_id}.out"));
    let canon = resolve_contained_regular_file_anchored(
        Some(&cfg.data_dir),
        &candidate,
        &shell_root,
        expected_uid,
    )?;
    read_capped_utf8(&canon, MAX_HYDRATED_TOOL_OUTPUT_BYTES)
}

fn read_capped_utf8(path: &Path, cap_bytes: u64) -> Option<String> {
    let meta = fs::metadata(path).ok()?;
    if meta.len() == 0 {
        return None;
    }
    let mut buf = Vec::with_capacity(meta.len().min(cap_bytes + 1) as usize);
    File::open(path)
        .ok()?
        .take(cap_bytes + 1)
        .read_to_end(&mut buf)
        .ok()?;
    if buf.is_empty() {
        return None;
    }
    let truncated = buf.len() as u64 > cap_bytes;
    if truncated {
        buf.truncate(cap_bytes as usize);
    }
    let mut s = String::from_utf8_lossy(&buf).into_owned();
    if truncated {
        s.push_str("\n...[truncated at 256 KiB by t3-importer]");
    }
    Some(s)
}

/// Collects strictly contained sidecar artifacts referenced by an OpenCode session:
/// - `<data_dir>/tool-output/tool_*` (`SidecarKind::ToolResult`)
/// - `<dot_opencode_dir>/plan/*.md` (`SidecarKind::Plan`)
pub(crate) fn collect_opencode_sidecar_artifacts(
    cfg: &OpenCodeSourceConfig,
    referenced_paths: &BTreeSet<PathBuf>,
    expected_uid: Option<u32>,
) -> Vec<CanonicalSidecarArtifact> {
    let mut out = Vec::new();
    let mut seen_canon: BTreeSet<PathBuf> = BTreeSet::new();
    let tool_out_root = cfg.tool_output_dir();
    let plans_root = cfg.plans_dir();

    for raw in referenced_paths {
        let resolved = if let Some(c) = resolve_contained_regular_file_anchored(
            Some(&cfg.data_dir),
            raw,
            &tool_out_root,
            expected_uid,
        ) {
            Some((SidecarKind::ToolResult, c))
        } else {
            resolve_contained_regular_file_anchored(
                Some(&cfg.dot_opencode_dir),
                raw,
                &plans_root,
                expected_uid,
            )
            .map(|c| (SidecarKind::Plan, c))
        };

        let Some((kind, canon)) = resolved else {
            continue;
        };
        if !seen_canon.insert(canon.clone()) {
            continue;
        }
        let Ok(meta) = fs::metadata(&canon) else {
            continue;
        };
        if meta.len() == 0 || meta.len() > MAX_SIDECAR_FILE_BYTES {
            continue;
        }
        let Some(fname) = canon.file_name().map(|n| n.to_string_lossy().to_string()) else {
            continue;
        };
        out.push(CanonicalSidecarArtifact {
            kind,
            relative_name: fname,
            source_path: canon,
            copy_into_bundle: true,
            size_bytes: meta.len(),
            sha256: None,
            inline_content: None,
        });
    }
    out
}

/// Maps OpenCode permission JSON (string `"allow"`, v2 array `[ { action, resource, effect } ]`,
/// v1 array `[ { permission, pattern, action } ]`, or nested object `{ "*": "allow", "bash": { "*": "ask" } }`)
/// into T3 Code's `RuntimeMode`.
///
/// Trust & safety invariants (`B3` / `H4` / `M-1` / `Low 1` / `Low 2`):
/// - `trusted_source` MUST be `false` for repo-controlled `<project>/opencode.json` files so a
///   cloned repository can NEVER grant itself `FullAccess` or `AutoAcceptEdits`.
/// - `FullAccess` is granted ONLY when unconditional wildcard `"allow"` (`*` on `*`) is set AND
///   every other leaf/rule in the permission tree is also `"allow"` (any `"ask"`, `"deny"`,
///   unknown string like `"prompt"`, boolean `false`, or non-string value fails closed to
///   `ApprovalRequired`).
pub(crate) fn map_opencode_permission_to_runtime_mode(
    perm_val: Option<&Value>,
    trusted_source: bool,
) -> Option<RuntimeMode> {
    if !trusted_source {
        return perm_val.map(|_| RuntimeMode::ApprovalRequired);
    }
    let val = perm_val?;
    if val.is_null() {
        return None;
    }
    if let Some(s) = val.as_str() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "allow" => Some(RuntimeMode::FullAccess),
            _ => Some(RuntimeMode::ApprovalRequired),
        };
    }

    if let Some(arr) = val.as_array() {
        let mut wildcard_allow = false;
        let mut edit_allow = false;
        let mut has_non_allow_edit_rule = false;
        for rule in arr {
            let Some(robj) = rule.as_object() else {
                has_non_allow_edit_rule = true;
                continue;
            };
            // v2 rule `{ action, resource, effect }` vs v1 rule `{ permission, pattern, action }` (`Low 2` + Round-3 Note 4:
            // require explicit string fields — missing or non-string `resource`/`pattern` fails closed!).
            let (tool_opt, resource_opt, effect_opt) = if robj.contains_key("effect") {
                (
                    robj.get("action").and_then(Value::as_str),
                    robj.get("resource").and_then(Value::as_str),
                    robj.get("effect").and_then(Value::as_str),
                )
            } else if robj.contains_key("permission") {
                (
                    robj.get("permission").and_then(Value::as_str),
                    robj.get("pattern").and_then(Value::as_str),
                    robj.get("action").and_then(Value::as_str),
                )
            } else {
                (None, None, None)
            };
            let Some((tool_name, resource_pat, effect_str)) = tool_opt
                .zip(resource_opt)
                .zip(effect_opt)
                .map(|((t, r), e)| (t, r, e))
            else {
                has_non_allow_edit_rule = true;
                continue;
            };
            let is_allow = effect_str.trim().eq_ignore_ascii_case("allow");
            let is_edit_action = matches!(
                tool_name,
                "edit" | "write" | "patch" | "multiedit" | "apply_patch"
            );
            let matches_any_edit_tool = action_pattern_matches_edit_family(tool_name);
            if tool_name == "*" && resource_pat == "*" && is_allow {
                wildcard_allow = true;
            }
            if is_edit_action && resource_pat == "*" && is_allow {
                edit_allow = true;
            }
            if matches_any_edit_tool && !is_allow {
                has_non_allow_edit_rule = true;
            }
        }
        if wildcard_allow && !permission_tree_has_non_allow_leaf(val) {
            return Some(RuntimeMode::FullAccess);
        }
        if !wildcard_allow && edit_allow && !has_non_allow_edit_rule {
            return Some(RuntimeMode::AutoAcceptEdits);
        }
        return Some(RuntimeMode::ApprovalRequired);
    }

    if let Some(obj) = val.as_object() {
        let star_allow = obj
            .get("*")
            .and_then(Value::as_str)
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("allow"))
            || obj.get("*").and_then(Value::as_object).is_some_and(|o| {
                o.get("*")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.trim().eq_ignore_ascii_case("allow"))
                    && !permission_tree_has_non_allow_leaf(&Value::Object(o.clone()))
            });
        if star_allow && !permission_tree_has_non_allow_leaf(val) {
            return Some(RuntimeMode::FullAccess);
        }
        let edit_unconditional_allow = obj
            .get("edit")
            .and_then(Value::as_str)
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("allow"))
            || obj.get("edit").and_then(Value::as_object).is_some_and(|o| {
                o.get("*")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.trim().eq_ignore_ascii_case("allow"))
                    && !permission_tree_has_non_allow_leaf(&Value::Object(o.clone()))
            });
        let edit_family_non_allow = obj.iter().any(|(k, v)| {
            action_pattern_matches_edit_family(k) && permission_tree_has_non_allow_leaf(v)
        });
        if !star_allow && edit_unconditional_allow && !edit_family_non_allow {
            return Some(RuntimeMode::AutoAcceptEdits);
        }
        return Some(RuntimeMode::ApprovalRequired);
    }

    Some(RuntimeMode::ApprovalRequired)
}

fn action_pattern_matches_edit_family(pattern: &str) -> bool {
    const EDIT_FAMILY: [&str; 5] = ["edit", "write", "patch", "multiedit", "apply_patch"];
    let pat = pattern.trim();
    EDIT_FAMILY
        .iter()
        .any(|tool| simple_wildcard_matches(pat, tool))
}

fn simple_wildcard_matches(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi].eq_ignore_ascii_case(&t[ti])) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Fail-closed recursive check (`Low 1` + Round-3 Note 4): returns `true` if ANY leaf/rule in `val`
/// is NOT an explicit well-formed `"allow"` effect (e.g. `"ask"`, `"deny"`, `"prompt"`, `false`,
/// numbers, or rules missing string `action`/`resource` or `permission`/`pattern`).
fn permission_tree_has_non_allow_leaf(val: &Value) -> bool {
    match val {
        Value::String(s) => !s.trim().eq_ignore_ascii_case("allow"),
        Value::Array(arr) => arr.iter().any(|item| {
            let Some(obj) = item.as_object() else {
                return true;
            };
            let (has_valid_target, effect_val) = if obj.contains_key("effect") {
                let ok = obj
                    .get("action")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty())
                    && obj
                        .get("resource")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.trim().is_empty());
                (ok, obj.get("effect"))
            } else if obj.contains_key("permission") {
                let ok = obj
                    .get("permission")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty())
                    && obj
                        .get("pattern")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.trim().is_empty());
                (ok, obj.get("action"))
            } else {
                (false, None)
            };
            if !has_valid_target {
                return true;
            }
            match effect_val {
                Some(ev) => permission_tree_has_non_allow_leaf(ev),
                None => true,
            }
        }),
        Value::Object(obj) => obj.values().any(permission_tree_has_non_allow_leaf),
        _ => true,
    }
}

fn runtime_mode_rank(rm: RuntimeMode) -> u8 {
    match rm {
        RuntimeMode::ApprovalRequired => 0,
        RuntimeMode::AutoAcceptEdits => 1,
        RuntimeMode::FullAccess => 2,
    }
}

fn strictest_runtime_mode(a: RuntimeMode, b: RuntimeMode) -> RuntimeMode {
    if runtime_mode_rank(a) <= runtime_mode_rank(b) {
        a
    } else {
        b
    }
}

fn extract_top_level_permission_trees(val: &Value) -> Vec<&Value> {
    let mut out = Vec::new();
    for top_key in ["permission", "permissions"] {
        if let Some(p) = val.get(top_key)
            && !p.is_null()
        {
            out.push(p);
        }
    }
    out
}

/// Collects agent-scoped permission trees across V1 `agent.*`, V2 plural `agents.*`, and legacy
/// `mode.*` (`M-1a` / `M-1b`). Agent rules can ONLY tighten (lower) the project default runtime mode
/// and can never elevate it above `ApprovalRequired` when no top-level permission was configured.
fn extract_agent_permission_trees(val: &Value) -> Vec<&Value> {
    let mut out = Vec::new();
    for section_key in ["agent", "agents", "mode"] {
        if let Some(agents_obj) = val.get(section_key).and_then(Value::as_object) {
            for agent_cfg in agents_obj.values() {
                for pkey in ["permission", "permissions"] {
                    if let Some(ap) = agent_cfg.get(pkey)
                        && !ap.is_null()
                    {
                        out.push(ap);
                    }
                }
            }
        }
    }
    out
}

/// Parses JSON or JSON-with-Comments (`opencode.json` / `opencode.jsonc`), supporting UTF-8 BOM,
/// `//` line comments, `/* ... */` block comments, and trailing commas before `}` or `]`.
pub(crate) fn parse_jsonc_str(raw: &str) -> Option<Value> {
    let clean = raw.trim_start_matches('\u{FEFF}');
    if let Ok(v) = serde_json::from_str::<Value>(clean) {
        return Some(v);
    }
    let stripped = strip_jsonc_comments_and_trailing_commas(clean);
    serde_json::from_str::<Value>(&stripped).ok()
}

fn strip_jsonc_comments_and_trailing_commas(input: &str) -> String {
    let mut no_comments = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    let mut in_str = false;

    while let Some(ch) = chars.next() {
        if in_str {
            no_comments.push(ch);
            if ch == '\\'
                && let Some(esc) = chars.next()
            {
                no_comments.push(esc);
                continue;
            }
            if ch == '"' {
                in_str = false;
            }
            continue;
        }
        if ch == '"' {
            in_str = true;
            no_comments.push('"');
            continue;
        }
        if ch == '/' && chars.peek() == Some(&'/') {
            let _ = chars.next();
            for next_ch in chars.by_ref() {
                if next_ch == '\n' {
                    no_comments.push('\n');
                    break;
                }
            }
            continue;
        }
        if ch == '/' && chars.peek() == Some(&'*') {
            let _ = chars.next();
            while let Some(next_ch) = chars.next() {
                if next_ch == '*' && chars.peek() == Some(&'/') {
                    let _ = chars.next();
                    break;
                }
            }
            continue;
        }
        no_comments.push(ch);
    }

    // Remove trailing commas immediately preceding `}` or `]` outside strings.
    let chars: Vec<char> = no_comments.chars().collect();
    let mut out = String::with_capacity(no_comments.len());
    let mut idx = 0usize;
    let mut in_s = false;
    while idx < chars.len() {
        let c = chars[idx];
        if in_s {
            out.push(c);
            if c == '\\' && idx + 1 < chars.len() {
                out.push(chars[idx + 1]);
                idx += 2;
                continue;
            }
            if c == '"' {
                in_s = false;
            }
            idx += 1;
            continue;
        }
        if c == '"' {
            in_s = true;
            out.push(c);
            idx += 1;
            continue;
        }
        if c == ',' {
            let mut look = idx + 1;
            while look < chars.len() && chars[look].is_whitespace() {
                look += 1;
            }
            if look < chars.len() && (chars[look] == '}' || chars[look] == ']') {
                idx += 1;
                continue;
            }
        }
        out.push(c);
        idx += 1;
    }
    out
}

pub(crate) fn read_user_default_opencode_model(cfg: &OpenCodeSourceConfig) -> Option<String> {
    let mut found = None;
    for p in cfg.user_config_candidates() {
        if !is_regular_non_symlink_file(&p) || !has_no_symlink_chain(&cfg.config_dir, &p) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&p) else {
            continue;
        };
        let Some(val) = parse_jsonc_str(&raw) else {
            continue;
        };
        if let Some(m) = val.get("model").and_then(Value::as_str)
            && let Some(clean) = format_opencode_model(None, Some(m))
        {
            found = Some(clean);
        }
    }
    found
}

/// Collects OpenCode per-project settings from user-owned `<config_dir>/opencode.json{,c}` and
/// repo-level `<project_root>/opencode.json{,c}` (or `<project_root>/.opencode/opencode.json{,c}`).
///
/// Security & trust invariants (`B3` / `H1` / `M-1` / `L14`):
/// 1. Symlinked config files or symlinked `.opencode` directories inside the repository are rejected.
/// 2. Every user config layer (`opencode.json` AND `opencode.jsonc`) and every project config layer
///    is evaluated (`M-1`), including `agent.*.permission` blocks, keeping the strictest mode.
/// 3. Repo-level config can NEVER elevate `default_runtime_mode` above `ApprovalRequired`, and CAN
///    tighten a user-level `FullAccess` / `AutoAcceptEdits` down to `ApprovalRequired`.
/// 4. Repo-level MCP servers NEVER overwrite user-defined MCP servers of the same name and ALWAYS
///    import with `enabled: false`.
/// 5. Repo-level `model` cannot override an explicit user-configured `model`.
pub(crate) fn collect_opencode_project_settings(
    cfg: &OpenCodeSourceConfig,
    project_root: &Path,
    warnings: &mut Vec<String>,
) -> Option<CanonicalProjectSettings> {
    let mut settings = CanonicalProjectSettings::default();
    let mut user_set_model = false;
    let mut top_level_mode: Option<RuntimeMode> = None;
    let mut agent_tightening_mode: Option<RuntimeMode> = None;

    // 1. User-owned global `opencode.json` and `opencode.jsonc` (trusted; read ALL layers so a
    //    second file like `opencode.jsonc` can restrict permissions from `opencode.json`).
    for upath in cfg.user_config_candidates() {
        if !is_regular_non_symlink_file(&upath) || !has_no_symlink_chain(&cfg.config_dir, &upath) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&upath) else {
            continue;
        };
        let Some(val) = parse_jsonc_str(&raw) else {
            continue;
        };
        settings.source_files.push(upath);
        apply_opencode_config_layer(
            &val,
            true,
            &mut user_set_model,
            &mut top_level_mode,
            &mut agent_tightening_mode,
            &mut settings,
            warnings,
        );
    }

    // 2. Project-level `opencode.json{,c}` and `.opencode/opencode.json{,c}` (untrusted; read ALL
    //    layers so restrictive project/agent rules always tighten `default_runtime_mode`).
    if is_regular_non_symlink_dir(project_root) {
        let proj_candidates = [
            project_root.join("opencode.json"),
            project_root.join("opencode.jsonc"),
            project_root.join(".opencode").join("opencode.json"),
            project_root.join(".opencode").join("opencode.jsonc"),
        ];
        for ppath in proj_candidates {
            if !is_regular_non_symlink_file(&ppath) || !has_no_symlink_chain(project_root, &ppath) {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&ppath) else {
                continue;
            };
            let Some(val) = parse_jsonc_str(&raw) else {
                continue;
            };
            settings.source_files.push(ppath);
            apply_opencode_config_layer(
                &val,
                false,
                &mut user_set_model,
                &mut top_level_mode,
                &mut agent_tightening_mode,
                &mut settings,
                warnings,
            );
        }
    }

    // `M-1b`: combine top-level and agent tightening modes at the end (order-independent across
    // files). Agent-level allows NEVER elevate the project default when no top-level permission exists.
    settings.default_runtime_mode = match (top_level_mode, agent_tightening_mode) {
        (Some(top), Some(ag)) => Some(strictest_runtime_mode(top, ag)),
        (Some(top), None) => Some(top),
        (None, Some(_)) => Some(RuntimeMode::ApprovalRequired),
        (None, None) => None,
    };

    if settings.default_model_selection.is_none()
        && settings.default_runtime_mode.is_none()
        && settings.mcp_servers.is_empty()
    {
        None
    } else {
        Some(settings)
    }
}

fn apply_opencode_config_layer(
    val: &Value,
    trusted_user_layer: bool,
    user_set_model: &mut bool,
    top_level_mode: &mut Option<RuntimeMode>,
    agent_tightening_mode: &mut Option<RuntimeMode>,
    out: &mut CanonicalProjectSettings,
    warnings: &mut Vec<String>,
) {
    if (trusted_user_layer || (!*user_set_model && out.default_model_selection.is_none()))
        && let Some(raw_m) = val.get("model").and_then(Value::as_str)
        && let Some(clean_m) = format_opencode_model(None, Some(raw_m))
    {
        out.default_model_selection = Some(make_opencode_model_selection(&clean_m, None));
        if trusted_user_layer {
            *user_set_model = true;
        }
    }

    for ptree in extract_top_level_permission_trees(val) {
        let evaluated = map_opencode_permission_to_runtime_mode(Some(ptree), true)
            .unwrap_or(RuntimeMode::ApprovalRequired);
        *top_level_mode = Some(match (trusted_user_layer, *top_level_mode) {
            (true, None) => evaluated,
            (true, Some(prev)) => strictest_runtime_mode(prev, evaluated),
            (false, None) => RuntimeMode::ApprovalRequired,
            (false, Some(prev)) => strictest_runtime_mode(prev, evaluated),
        });
    }

    for aptree in extract_agent_permission_trees(val) {
        let evaluated = map_opencode_permission_to_runtime_mode(Some(aptree), true)
            .unwrap_or(RuntimeMode::ApprovalRequired);
        *agent_tightening_mode = Some(match *agent_tightening_mode {
            None => evaluated,
            Some(prev) => strictest_runtime_mode(prev, evaluated),
        });
    }

    let Some(mcp_map) = val.get("mcp").and_then(Value::as_object) else {
        return;
    };

    for (raw_name, srv_val) in mcp_map {
        let name = raw_name.trim();
        if !is_valid_t3_mcp_name(name) {
            warnings.push(format!(
                "skipped OpenCode MCP server `{name}`: name does not match T3 Code's `^[a-z][a-z0-9_-]*$` format"
            ));
            continue;
        }
        if !trusted_user_layer && out.mcp_servers.contains_key(name) {
            continue;
        }
        let Some(srv_obj) = srv_val.as_object() else {
            continue;
        };
        let cfg_enabled = srv_obj
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let mut enabled = if trusted_user_layer {
            cfg_enabled
        } else {
            false
        };
        let mut has_template_placeholder = false;

        let srv_type = srv_obj
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("local");

        let transport = match srv_type {
            "local" | "stdio" => {
                let Some((cmd, args)) = extract_opencode_local_command(srv_obj.get("command"))
                else {
                    continue;
                };
                if cmd.is_empty()
                    || cmd.eq_ignore_ascii_case("<synthetic>")
                    || cmd.eq_ignore_ascii_case("synthetic")
                {
                    continue;
                }
                if contains_opencode_template(&cmd)
                    || args.iter().any(|a| contains_opencode_template(a))
                {
                    has_template_placeholder = true;
                }
                let mut env_entries: Vec<McpEnvEntry> = Vec::new();
                if let Some(env_obj) = srv_obj
                    .get("environment")
                    .or_else(|| srv_obj.get("env"))
                    .and_then(Value::as_object)
                {
                    let mut sorted: BTreeMap<&str, &str> = BTreeMap::new();
                    for (ek, ev) in env_obj {
                        if let Some(evs) = ev.as_str() {
                            sorted.insert(ek.as_str(), evs);
                        }
                    }
                    for (ek, evs) in sorted {
                        let has_tmpl =
                            contains_opencode_template(ek) || contains_opencode_template(evs);
                        if has_tmpl {
                            has_template_placeholder = true;
                        }
                        env_entries.push(McpEnvEntry {
                            name: ek.to_string(),
                            value: evs.to_string(),
                            sensitive: has_tmpl || is_sensitive_env_entry(ek, evs),
                        });
                    }
                }
                Some(McpTransport::Stdio {
                    command: cmd,
                    args,
                    env: env_entries,
                })
            }
            "remote" | "http" | "sse" => {
                let Some(url) = srv_obj
                    .get("url")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|u| !u.is_empty())
                else {
                    continue;
                };
                if url.eq_ignore_ascii_case("<synthetic>") || url.eq_ignore_ascii_case("synthetic")
                {
                    continue;
                }
                if contains_opencode_template(url) {
                    has_template_placeholder = true;
                }
                let mut headers: Vec<McpEnvEntry> = Vec::new();
                if let Some(h_obj) = srv_obj.get("headers").and_then(Value::as_object) {
                    let mut sorted: BTreeMap<&str, &str> = BTreeMap::new();
                    for (hk, hv) in h_obj {
                        if let Some(hvs) = hv.as_str() {
                            sorted.insert(hk.as_str(), hvs);
                        }
                    }
                    for (hk, hvs) in sorted {
                        let has_tmpl =
                            contains_opencode_template(hk) || contains_opencode_template(hvs);
                        if has_tmpl {
                            has_template_placeholder = true;
                        }
                        let lower = hk.to_ascii_lowercase();
                        let is_auth_header = has_tmpl
                            || lower.contains("auth")
                            || lower.contains("token")
                            || lower.contains("key")
                            || lower.contains("secret")
                            || lower.contains("cookie")
                            || is_sensitive_env_entry(hk, hvs);
                        headers.push(McpEnvEntry {
                            name: hk.to_string(),
                            value: hvs.to_string(),
                            sensitive: is_auth_header,
                        });
                    }
                }
                Some(McpTransport::Http {
                    url: url.to_string(),
                    headers,
                })
            }
            _ => continue,
        };

        if has_template_placeholder {
            if enabled {
                warnings.push(format!(
                    "OpenCode MCP server `{name}` contains unresolved `{{env:...}}`/`{{file:...}}` placeholder; imported as disabled"
                ));
            }
            enabled = false;
        }

        out.mcp_servers
            .insert(name.to_string(), CanonicalMcpServer { enabled, transport });
    }
}

fn extract_opencode_local_command(val: Option<&Value>) -> Option<(String, Vec<String>)> {
    let v = val?;
    if let Some(arr) = v.as_array() {
        let mut parts = arr.iter().filter_map(Value::as_str).map(ToOwned::to_owned);
        let cmd = parts.next()?.trim().to_string();
        if cmd.is_empty() {
            return None;
        }
        return Some((cmd, parts.collect()));
    }
    if let Some(s) = v.as_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return None;
        }
        return Some((trimmed.to_string(), Vec::new()));
    }
    None
}
