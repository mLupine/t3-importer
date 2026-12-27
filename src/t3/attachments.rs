use std::fs;
use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result};
use tempfile::NamedTempFile;

use crate::id::{
    attachment_disk_filename, deterministic_attachment_id, infer_extension, sha256_bytes,
};
use crate::model::{CanonicalAttachment, T3AttachmentId, T3ThreadId};
use crate::t3::T3Paths;

#[derive(Debug, Clone)]
pub struct MaterializedAttachment {
    pub attachment_id: T3AttachmentId,
    pub disk_path: PathBuf,
    pub written: bool,
}

/// Atomically writes a single attachment to `~/.t3/userdata/attachments/<id>.<ext>` using
/// deterministic content-addressed IDs + temp-file-and-rename.
/// If the target already exists with identical bytes (verified by length + SHA-256), skips writing.
pub fn materialize_attachment(
    paths: &T3Paths,
    thread_id: &T3ThreadId,
    att: &CanonicalAttachment,
    dry_run: bool,
) -> Result<MaterializedAttachment> {
    let ext = infer_extension(att.kind, &att.mime_type, &att.name);
    let attachment_id =
        deterministic_attachment_id(thread_id, &att.sha256, &att.slot_key, att.kind, Some(&ext));
    let filename = attachment_disk_filename(&attachment_id, att.kind, &att.mime_type, &att.name);
    let disk_path = paths.attachments_dir.join(filename);

    if disk_path.is_file()
        && let Ok(meta) = fs::metadata(&disk_path)
        && meta.len() == att.bytes.len() as u64
        && let Ok(existing) = fs::read(&disk_path)
        && sha256_bytes(&existing) == att.sha256
    {
        return Ok(MaterializedAttachment {
            attachment_id,
            disk_path,
            written: false,
        });
    }

    if dry_run {
        return Ok(MaterializedAttachment {
            attachment_id,
            disk_path,
            written: true,
        });
    }

    fs::create_dir_all(&paths.attachments_dir)
        .with_context(|| format!("creating {}", paths.attachments_dir.display()))?;
    let mut tmp = NamedTempFile::new_in(&paths.attachments_dir).with_context(|| {
        format!(
            "creating temp attachment in {}",
            paths.attachments_dir.display()
        )
    })?;
    tmp.write_all(&att.bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(&disk_path).map_err(|e| {
        anyhow::anyhow!("persisting attachment {}: {}", disk_path.display(), e.error)
    })?;

    Ok(MaterializedAttachment {
        attachment_id,
        disk_path,
        written: true,
    })
}
