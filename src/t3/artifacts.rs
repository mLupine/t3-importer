use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result};
use tempfile::NamedTempFile;

use crate::id::sha256_bytes;
use crate::model::{CanonicalSidecarArtifact, NativeSessionId, SidecarKind, SourceKind};
use crate::t3::T3Paths;

#[derive(Debug, Clone)]
pub struct SyncedArtifact {
    pub artifact: CanonicalSidecarArtifact,
    pub target_path: PathBuf,
    pub copied: bool,
}

/// Copies volatile or session-local artifacts (scratchpad, plans, tool-results, file-history, workflows)
/// into `~/.t3/imported/<source>/<session-id>/<kind>/<name>` atomically, skipping unchanged files.
/// Also preserves references to previously copied files in the bundle if their `/tmp` source vanished.
/// Memory files (`copy_into_bundle == false`) are linked directly to their original location.
pub fn sync_sidecar_artifacts(
    paths: &T3Paths,
    source: SourceKind,
    native_session_id: &NativeSessionId,
    artifacts: &[CanonicalSidecarArtifact],
    dry_run: bool,
) -> Result<Vec<SyncedArtifact>> {
    let bundle_root = paths
        .imported_artifacts_dir
        .join(source.slug())
        .join(native_session_id.as_str());

    let mut out = Vec::with_capacity(artifacts.len());
    let mut covered_targets: BTreeSet<PathBuf> = BTreeSet::new();

    for art in artifacts {
        if !art.copy_into_bundle {
            covered_targets.insert(art.source_path.clone());
            out.push(SyncedArtifact {
                artifact: art.clone(),
                target_path: art.source_path.clone(),
                copied: false,
            });
            continue;
        }

        let target_dir = bundle_root.join(art.kind.subdir());
        let target_path = target_dir.join(&art.relative_name);
        covered_targets.insert(target_path.clone());

        let needs_copy = if target_path.is_file() {
            match (fs::metadata(&target_path), &art.sha256) {
                (Ok(meta), Some(expected_hash)) if meta.len() == art.size_bytes => {
                    match fs::read(&target_path) {
                        Ok(bytes) => sha256_bytes(&bytes) != *expected_hash,
                        Err(_) => true,
                    }
                }
                (Ok(meta), None) => meta.len() != art.size_bytes,
                _ => true,
            }
        } else {
            true
        };

        if needs_copy && !dry_run {
            fs::create_dir_all(&target_dir)
                .with_context(|| format!("creating {}", target_dir.display()))?;
            let disk_bytes;
            let bytes: &[u8] = match &art.inline_content {
                Some(inline) => inline.as_slice(),
                None => {
                    disk_bytes = fs::read(&art.source_path).with_context(|| {
                        format!("reading sidecar artifact {}", art.source_path.display())
                    })?;
                    disk_bytes.as_slice()
                }
            };
            let mut tmp = NamedTempFile::new_in(&target_dir)?;
            tmp.write_all(bytes)?;
            tmp.as_file().sync_all()?;
            tmp.persist(&target_path).map_err(|e| {
                anyhow::anyhow!("persisting artifact {}: {}", target_path.display(), e.error)
            })?;
        }

        out.push(SyncedArtifact {
            artifact: art.clone(),
            target_path,
            copied: needs_copy,
        });
    }

    // Preserve any previously copied files already stored in `bundle_root` even if their
    // original volatile source (e.g. `/tmp/claude-*`) was purged before this re-import.
    if bundle_root.is_dir() {
        for kind in [
            SidecarKind::Scratchpad,
            SidecarKind::Plan,
            SidecarKind::ToolResult,
            SidecarKind::FileHistory,
            SidecarKind::Workflow,
            SidecarKind::SettingsSnapshot,
        ] {
            let sub = bundle_root.join(kind.subdir());
            let Ok(rd) = fs::read_dir(&sub) else {
                continue;
            };
            for entry in rd.flatten() {
                let p = entry.path();
                if !p.is_file() || covered_targets.contains(&p) {
                    continue;
                }
                let size_bytes = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                let relative_name = entry.file_name().to_string_lossy().to_string();
                covered_targets.insert(p.clone());
                out.push(SyncedArtifact {
                    artifact: CanonicalSidecarArtifact {
                        kind,
                        relative_name,
                        source_path: p.clone(),
                        copy_into_bundle: true,
                        size_bytes,
                        sha256: None,
                        inline_content: None,
                    },
                    target_path: p,
                    copied: false,
                });
            }
        }
    }

    out.sort_by(|a, b| {
        a.artifact
            .kind
            .cmp(&b.artifact.kind)
            .then_with(|| a.artifact.relative_name.cmp(&b.artifact.relative_name))
    });

    Ok(out)
}

pub fn format_artifacts_notice(synced: &[SyncedArtifact]) -> Option<String> {
    if synced.is_empty() {
        return None;
    }
    let mut lines = vec![format!(
        "Imported {} session artifact(s) alongside this transcript:",
        synced.len()
    )];
    for item in synced.iter().take(50) {
        let mode = if item.artifact.copy_into_bundle {
            "copied"
        } else {
            "linked"
        };
        lines.push(format!(
            "- [{}] {} ({mode}): {}",
            item.artifact.kind.subdir(),
            item.artifact.relative_name,
            item.target_path.display()
        ));
    }
    if synced.len() > 50 {
        lines.push(format!("... and {} more artifact(s)", synced.len() - 50));
    }
    Some(lines.join("\n"))
}
