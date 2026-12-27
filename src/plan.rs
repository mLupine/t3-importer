use serde::{Deserialize, Serialize};

use crate::id::{project_id, thread_id};
use crate::model::{
    CanonicalSession, NativeSessionId, SourceKind, T3ProjectId, T3ThreadId, ThreadState,
};
use crate::t3::read::ExistingT3State;

#[derive(Debug, Clone, Default)]
pub struct PlanOptions {
    pub include_t3_originated: bool,
    pub include_external_mirrors: bool,
    pub explicit_selection: bool,
    pub import_settings: bool,
    pub import_artifacts: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum PlanAction {
    Create,
    Update {
        previous_run_count: usize,
        new_run_count: usize,
        previous_item_count: usize,
        estimated_new_items: usize,
    },
    SkipT3Owned {
        existing_thread_id: T3ThreadId,
    },
    SkipContinued {
        existing_thread_id: T3ThreadId,
        importer_run_count: usize,
        native_t3_run_count: usize,
        unimported_source_turns: usize,
    },
    SkipDeleted {
        existing_thread_id: T3ThreadId,
    },
    SkipT3Originated {
        reason: String,
    },
    SkipExternalMirror {
        reason: String,
    },
}

impl PlanAction {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Create => "create",
            Self::Update { .. } => "update",
            Self::SkipT3Owned { .. } => "skip:t3-owned",
            Self::SkipContinued { .. } => "skip:continued",
            Self::SkipDeleted { .. } => "skip:deleted",
            Self::SkipT3Originated { .. } => "skip:t3-originated",
            Self::SkipExternalMirror { .. } => "skip:external-mirror",
        }
    }

    pub fn is_mutating(&self) -> bool {
        matches!(self, Self::Create | Self::Update { .. })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionPlan {
    pub source: SourceKind,
    pub native_session_id: NativeSessionId,
    pub target_project_id: T3ProjectId,
    pub create_project: bool,
    pub project_root: String,
    pub project_title: String,
    pub target_thread_id: T3ThreadId,
    pub thread_title: String,
    pub preserve_user_title: bool,
    pub action: PlanAction,
    pub turn_count: usize,
    pub item_count: usize,
    pub attachment_count: usize,
    pub subagent_count: usize,
    pub sidecar_artifact_count: usize,
    pub has_project_settings: bool,
    pub warnings: Vec<String>,
}

/// Pure, side-effect-free reconciliation planner.
/// Computes the exact state transition from `(CanonicalSession, ExistingT3State)`.
pub fn plan_session(
    session: &CanonicalSession,
    existing: &ExistingT3State,
    opts: &PlanOptions,
) -> SessionPlan {
    let project_root_str = session.project_root.to_string_lossy().to_string();
    let (target_project_id, create_project) = match existing.resolve_project(&session.project_root)
    {
        Some(p) => (p.project_id.clone(), false),
        None => (project_id(&project_root_str), true),
    };

    let target_thread_id = thread_id(session.source, &session.native_session_id);
    let state = existing.classify_thread(session.source, &session.native_session_id);

    let turn_count = session.turns.len();
    let (item_count, attachment_count, subagent_count) = count_session_elements(session);
    let sidecar_artifact_count = if opts.import_artifacts {
        session.sidecar_artifacts.len()
    } else {
        0
    };
    let has_project_settings = opts.import_settings && session.project_settings.is_some();

    let (action, preserve_user_title) = match state {
        ThreadState::T3Owned { thread_id } => (
            PlanAction::SkipT3Owned {
                existing_thread_id: thread_id,
            },
            false,
        ),
        ThreadState::Deleted { thread_id } => (
            PlanAction::SkipDeleted {
                existing_thread_id: thread_id,
            },
            false,
        ),
        ThreadState::Continued {
            thread_id,
            importer_run_count,
            native_t3_run_count,
        } => {
            let unimported = turn_count.saturating_sub(importer_run_count);
            (
                PlanAction::SkipContinued {
                    existing_thread_id: thread_id,
                    importer_run_count,
                    native_t3_run_count,
                    unimported_source_turns: unimported,
                },
                true,
            )
        }
        ThreadState::Absent => {
            if session.is_external_mirror
                && !opts.include_external_mirrors
                && !opts.explicit_selection
            {
                (
                    PlanAction::SkipExternalMirror {
                        reason: "session is a flattened external mirror imported by Codex Desktop; pass --include-external-mirrors or --session <id> to import"
                            .to_string(),
                    },
                    false,
                )
            } else if session.entrypoint.is_t3_originated()
                && !opts.include_t3_originated
                && !opts.explicit_selection
            {
                (
                    PlanAction::SkipT3Originated {
                        reason: "session originated from T3 Code and is absent from statev2.sqlite (likely purged or spawned from T3); pass --include-t3-originated or --session <id> to import"
                            .to_string(),
                    },
                    false,
                )
            } else {
                (PlanAction::Create, false)
            }
        }
        ThreadState::Imported {
            existing_run_ids,
            existing_item_count,
            user_renamed_title,
            ..
        } => {
            let estimated_total_items =
                item_count + usize::from(sidecar_artifact_count > 0 && turn_count > 0);
            // Always run full payload-level reconciliation in `apply` so late tool results,
            // regenerated replies, growing subagents, and new PR links are never skipped;
            // `apply` reports `noop` with 0 mutations when every payload & file is identical.
            let action = PlanAction::Update {
                previous_run_count: existing_run_ids.len(),
                new_run_count: turn_count,
                previous_item_count: existing_item_count,
                estimated_new_items: estimated_total_items,
            };
            (action, user_renamed_title)
        }
    };

    SessionPlan {
        source: session.source,
        native_session_id: session.native_session_id.clone(),
        target_project_id,
        create_project,
        project_root: project_root_str,
        project_title: session.project_title.clone(),
        target_thread_id,
        thread_title: session.title.clone(),
        preserve_user_title,
        action,
        turn_count,
        item_count,
        attachment_count,
        subagent_count,
        sidecar_artifact_count,
        has_project_settings,
        warnings: session.warnings.clone(),
    }
}

fn count_session_elements(session: &CanonicalSession) -> (usize, usize, usize) {
    let mut items = 0usize;
    let mut attachments = 0usize;
    let mut subagents = 0usize;
    for turn in &session.turns {
        if !turn.user_text.is_empty() || !turn.user_attachments.is_empty() {
            items += 1;
            attachments += turn.user_attachments.len();
        }
        for item in &turn.items {
            items += 1;
            match item {
                crate::model::CanonicalItem::AssistantMessage { attachments: a, .. }
                | crate::model::CanonicalItem::SteeringUserMessage { attachments: a, .. }
                | crate::model::CanonicalItem::CommandExecution { attachments: a, .. }
                | crate::model::CanonicalItem::WebSearch { attachments: a, .. }
                | crate::model::CanonicalItem::DynamicTool { attachments: a, .. } => {
                    attachments += a.len()
                }
                crate::model::CanonicalItem::Subagent(sa) => {
                    subagents += 1;
                    attachments += sa.attachments.len();
                }
                _ => {}
            }
        }
    }
    (items, attachments, subagents)
}
