use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use chrono::{DateTime, Utc};

use crate::model::SidecarKind;

/// Canonicalizes `path` and strips Windows `\\?\` verbatim prefixes so canonicalized paths
/// match ordinary workspace roots and prefix comparisons across macOS, Linux, and Windows.
pub fn canonicalize_clean(path: &Path) -> io::Result<PathBuf> {
    let canon = fs::canonicalize(path)?;
    Ok(strip_windows_verbatim_prefix(canon))
}

pub fn strip_windows_verbatim_prefix(path: PathBuf) -> PathBuf {
    let Some(s) = path.to_str() else {
        return path;
    };
    if let Some(unc_rest) = s.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{unc_rest}"))
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        path
    }
}

/// Returns `true` if `path` contains any `..` (`ParentDir`) component.
pub fn has_parent_dir_component(path: &Path) -> bool {
    path.components().any(|c| matches!(c, Component::ParentDir))
}

/// Returns `true` iff `path` exists as a regular file and its final entry is NOT a symlink.
pub fn is_regular_non_symlink_file(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_file() && !m.file_type().is_symlink())
}

/// Returns `true` iff `path` exists as a directory and its final entry is NOT a symlink.
pub fn is_regular_non_symlink_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_dir() && !m.file_type().is_symlink())
}

/// Returns the deterministic modification timestamp of `path`, falling back to `UNIX_EPOCH`
/// (never wall-clock `Utc::now()`, which would break pass-2 idempotency).
pub fn deterministic_file_mtime(path: &Path) -> DateTime<Utc> {
    fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .map(DateTime::<Utc>::from)
        .unwrap_or(DateTime::<Utc>::UNIX_EPOCH)
}

/// Reads the owner UID of `reference_file` on Unix so `/tmp` artifacts owned by other local
/// users on a shared multi-user machine are rejected.
pub fn expected_owner_uid(reference_file: &Path) -> Option<u32> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(reference_file).ok().map(|m| m.uid())
    }
    #[cfg(not(unix))]
    {
        let _ = reference_file;
        None
    }
}

pub fn matches_expected_uid(meta: &fs::Metadata, expected_uid: Option<u32>) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        expected_uid.is_none_or(|uid| meta.uid() == uid)
    }
    #[cfg(not(unix))]
    {
        let _ = (meta, expected_uid);
        true
    }
}

/// Returns `true` iff `anchor` and every path component from `anchor` down to `target`
/// (inclusive of `target` itself!) exists and has NO symlink at any level.
pub fn has_no_symlink_chain(anchor: &Path, target: &Path) -> bool {
    let Ok(anchor_meta) = fs::symlink_metadata(anchor) else {
        return false;
    };
    if anchor_meta.file_type().is_symlink() {
        return false;
    }
    let Ok(rel) = target.strip_prefix(anchor) else {
        return false;
    };
    let mut cur = anchor.to_path_buf();
    for comp in rel.components() {
        if matches!(comp, Component::ParentDir) {
            return false;
        }
        cur.push(comp.as_os_str());
        match fs::symlink_metadata(&cur) {
            Ok(m) if !m.file_type().is_symlink() => {}
            _ => return false,
        }
    }
    true
}

fn has_symlink_below_root(root: &Path, candidate: &Path) -> bool {
    let Ok(rel) = candidate.strip_prefix(root) else {
        return false;
    };
    let mut cur = root.to_path_buf();
    for comp in rel.components() {
        cur.push(comp.as_os_str());
        match fs::symlink_metadata(&cur) {
            Ok(m) if m.file_type().is_symlink() => return true,
            Ok(_) => {}
            Err(_) => return true,
        }
    }
    false
}

/// Strictly validates that `candidate`:
/// 1. Is an absolute path with zero `..` traversal components.
/// 2. `allowed_root` itself is a real non-symlink directory (and, when `root_anchor` is given,
///    no directory between `root_anchor` and `allowed_root` is a symlink — blocking symlinked
///    `<sid>` or `<sid>/tool-results` directories!).
/// 3. Exists as a regular file whose `symlink_metadata` is NOT a symlink (and has no symlinked
///    intermediate components beneath `allowed_root`).
/// 4. Matches `expected_uid` on Unix.
/// 5. Canonicalizes strictly inside `canonicalize_clean(allowed_root)`.
pub fn resolve_contained_regular_file(
    candidate: &Path,
    allowed_root: &Path,
    expected_uid: Option<u32>,
) -> Option<PathBuf> {
    resolve_contained_regular_file_anchored(None, candidate, allowed_root, expected_uid)
}

pub fn resolve_contained_regular_file_anchored(
    root_anchor: Option<&Path>,
    candidate: &Path,
    allowed_root: &Path,
    expected_uid: Option<u32>,
) -> Option<PathBuf> {
    if !candidate.is_absolute() || has_parent_dir_component(candidate) {
        return None;
    }
    if !is_regular_non_symlink_dir(allowed_root) {
        return None;
    }
    if let Some(anchor) = root_anchor
        && !has_no_symlink_chain(anchor, allowed_root)
    {
        return None;
    }
    let sym_meta = fs::symlink_metadata(candidate).ok()?;
    if !sym_meta.file_type().is_file() || sym_meta.file_type().is_symlink() {
        return None;
    }
    if !matches_expected_uid(&sym_meta, expected_uid) {
        return None;
    }
    if candidate.starts_with(allowed_root) && has_symlink_below_root(allowed_root, candidate) {
        return None;
    }
    let canon_root = canonicalize_clean(allowed_root).ok()?;
    let canon_file = canonicalize_clean(candidate).ok()?;
    if canon_file == canon_root || !canon_file.starts_with(&canon_root) {
        return None;
    }
    if has_symlink_below_root(&canon_root, &canon_file) {
        return None;
    }
    Some(canon_file)
}

/// Allowlisted canonical roots for sidecar paths extracted from transcript text.
#[derive(Debug, Clone)]
pub struct AllowedArtifactRoots {
    pub claude_home: PathBuf,
    pub plans_dir: PathBuf,
    pub transcript_parent: Option<PathBuf>,
    pub sidecar_dir: PathBuf,
    pub temp_roots: Vec<PathBuf>,
    pub excluded_project_root: Option<PathBuf>,
    pub expected_uid: Option<u32>,
}

impl AllowedArtifactRoots {
    pub fn new(
        claude_home: &Path,
        transcript_parent: Option<&Path>,
        sidecar_dir: &Path,
        project_root: Option<&Path>,
        expected_uid: Option<u32>,
    ) -> Self {
        let mut temp_set: BTreeSet<PathBuf> = BTreeSet::new();
        for candidate in [
            PathBuf::from("/tmp"),
            PathBuf::from("/private/tmp"),
            std::env::temp_dir(),
        ] {
            if let Ok(c) = canonicalize_clean(&candidate) {
                temp_set.insert(c);
            }
        }
        let excluded_project_root = project_root.and_then(|p| canonicalize_clean(p).ok());
        Self {
            claude_home: claude_home.to_path_buf(),
            plans_dir: claude_home.join("plans"),
            transcript_parent: transcript_parent.map(Path::to_path_buf),
            sidecar_dir: sidecar_dir.to_path_buf(),
            temp_roots: temp_set.into_iter().collect(),
            excluded_project_root,
            expected_uid,
        }
    }

    /// Validates a transcript-referenced path against strict containment rules and returns
    /// `(SidecarKind, canonical_path)` iff safe to copy into `~/.t3/imported/`.
    pub fn validate_referenced_path(&self, candidate: &Path) -> Option<(SidecarKind, PathBuf)> {
        if !candidate.is_absolute() || has_parent_dir_component(candidate) {
            return None;
        }
        if let Some(canon) = resolve_contained_regular_file_anchored(
            Some(&self.claude_home),
            candidate,
            &self.plans_dir,
            self.expected_uid,
        ) {
            if self.is_inside_excluded_project(&canon) {
                return None;
            }
            return Some((SidecarKind::Plan, canon));
        }
        if let Some(canon) = resolve_contained_regular_file_anchored(
            self.transcript_parent.as_deref(),
            candidate,
            &self.sidecar_dir,
            self.expected_uid,
        ) {
            if self.is_inside_excluded_project(&canon) {
                return None;
            }
            return Some((SidecarKind::Scratchpad, canon));
        }
        for temp_root in &self.temp_roots {
            if let Some(canon) =
                resolve_contained_regular_file(candidate, temp_root, self.expected_uid)
            {
                if self.is_inside_excluded_project(&canon) {
                    return None;
                }
                if let Ok(rel) = canon.strip_prefix(temp_root) {
                    let comps: Vec<String> = rel
                        .components()
                        .map(|c| c.as_os_str().to_string_lossy().to_string())
                        .collect();
                    // Require either `/tmp/claude*/...` or an explicit `.../scratchpad/<file>` dir
                    // beneath the temp root (excluding the filename itself).
                    let starts_with_claude = comps
                        .first()
                        .is_some_and(|first| first.starts_with("claude"));
                    let in_scratchpad_dir = comps.len() >= 2
                        && comps[..comps.len() - 1].iter().any(|c| c == "scratchpad");
                    if starts_with_claude || in_scratchpad_dir {
                        return Some((SidecarKind::Scratchpad, canon));
                    }
                }
            }
        }
        None
    }

    fn is_inside_excluded_project(&self, canon: &Path) -> bool {
        self.excluded_project_root
            .as_ref()
            .is_some_and(|proj| canon.starts_with(proj))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn strips_windows_verbatim_prefixes() {
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from(r"\\?\C:\Users\alice\repo")),
            PathBuf::from(r"C:\Users\alice\repo")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from(r"\\?\UNC\srv\share\repo")),
            PathBuf::from(r"\\srv\share\repo")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from("/Users/alice/repo")),
            PathBuf::from("/Users/alice/repo")
        );
    }

    #[test]
    fn rejects_parent_traversal_relative_paths_outside_files_and_symlinks() {
        let dir = TempDir::new().unwrap();
        let allowed = dir.path().join("tool-results");
        fs::create_dir_all(&allowed).unwrap();
        let secret = dir.path().join("id_rsa");
        fs::write(&secret, "TOP SECRET KEY").unwrap();
        let valid = allowed.join("out.txt");
        fs::write(&valid, "ok").unwrap();

        let uid = expected_owner_uid(&valid);

        // Valid contained file succeeds.
        assert!(resolve_contained_regular_file(&valid, &allowed, uid).is_some());

        // Outside file rejected.
        assert!(resolve_contained_regular_file(&secret, &allowed, uid).is_none());

        // `..` traversal rejected even when target exists.
        let traversal = allowed.join("../id_rsa");
        assert!(resolve_contained_regular_file(&traversal, &allowed, uid).is_none());

        // Relative path rejected.
        assert!(
            resolve_contained_regular_file(Path::new("tool-results/out.txt"), &allowed, uid)
                .is_none()
        );

        // Wrong UID rejected on Unix.
        #[cfg(unix)]
        {
            let other_uid = uid.map(|u| u.wrapping_add(1));
            assert!(resolve_contained_regular_file(&valid, &allowed, other_uid).is_none());
        }

        // Symlink inside allowed root pointing outside (or inside) is rejected.
        #[cfg(unix)]
        {
            let link_out = allowed.join("evil.txt");
            std::os::unix::fs::symlink(&secret, &link_out).unwrap();
            assert!(resolve_contained_regular_file(&link_out, &allowed, uid).is_none());

            let link_in = allowed.join("alias.txt");
            std::os::unix::fs::symlink(&valid, &link_in).unwrap();
            assert!(resolve_contained_regular_file(&link_in, &allowed, uid).is_none());
        }
    }
}
