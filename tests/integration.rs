use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use rusqlite::Connection;
use serde_json::{Value, json};
use tempfile::TempDir;

use t3_importer::claude::{ClaudeSourceConfig, discover_sessions, load_session_from_path};
use t3_importer::id::thread_id;
use t3_importer::model::{NativeSessionId, RuntimeMode, SourceKind};
use t3_importer::plan::{PlanAction, PlanOptions, plan_session};
use t3_importer::t3::notify::find_t3_binary;
use t3_importer::t3::read::ExistingT3State;
use t3_importer::t3::verify::verify_imported_state;
use t3_importer::t3::write::{apply_session, apply_session_with_mode};
use t3_importer::t3::{
    ApplyMode, ApplySessionGuard, ServerOwnerLock, T3Paths, backup_database, detect_apply_mode,
    open_readonly, open_readwrite, open_readwrite_for_mode,
};

const MINIMAL_T3_SCHEMA_V188: &str = include_str!("fixtures/minimal_t3_schema_v188.sql");

// Valid 1x1 transparent PNG bytes for realistic image attachment testing.
const TINY_PNG: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
    0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00, 0x01, 0x00, 0x00,
    0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE,
    0x42, 0x60, 0x82,
];

static LIVE_T3_SERVER_LOCK: Mutex<()> = Mutex::new(());

fn maybe_t3_bin() -> Option<PathBuf> {
    find_t3_binary(&T3Paths::from_base_dir(PathBuf::new()))
}

fn has_node_ws() -> bool {
    Command::new("node")
        .args([
            "-e",
            "if (typeof WebSocket === 'undefined') process.exit(1);",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn pick_free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral localhost port")
        .local_addr()
        .expect("read ephemeral port")
        .port()
}

fn init_portable_schema_db(db_path: &Path) {
    if let Some(parent) = db_path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let conn = Connection::open(db_path).expect("open portable schema sqlite");
    conn.execute_batch("PRAGMA journal_mode = WAL;")
        .expect("enable WAL on portable schema sqlite");
    conn.execute_batch(MINIMAL_T3_SCHEMA_V188)
        .expect("apply minimal_t3_schema_v188.sql");
}

/// Initializes one clean T3 Code SQLite template once per test process.
/// Uses `t3 serve` when a local `t3` binary is installed (checkpointing WAL so single-file
/// `fs::copy` preserves all migrations), and transparently falls back to our committed
/// `tests/fixtures/minimal_t3_schema_v188.sql` fixture on clean machines and CI runners.
fn template_db_path() -> &'static PathBuf {
    static TEMPLATE: OnceLock<(TempDir, PathBuf)> = OnceLock::new();
    let (_, path) = TEMPLATE.get_or_init(|| {
        let dir = TempDir::new().expect("template tempdir");
        let db = dir.path().join("userdata/statev2.sqlite");
        if let Some(t3) = maybe_t3_bin() {
            let _live_lock = LIVE_T3_SERVER_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let port = pick_free_port();
            if let Ok(mut child) = Command::new(t3)
                .args([
                    "serve",
                    "--base-dir",
                    dir.path().to_str().unwrap(),
                    "--port",
                    &port.to_string(),
                ])
                .env("T3CODE_HOME", dir.path())
                .env("SHELL", "/bin/sh")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                let rt = dir.path().join("userdata/server-runtime.json");
                for _ in 0..80 {
                    if rt.is_file() && db.is_file() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
                let _ = child.kill();
                let _ = child.wait();
                if db.is_file()
                    && let Ok(c) = Connection::open(&db)
                {
                    let _ = c.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
                }
                let _ = fs::remove_file(dir.path().join("userdata/statev2.sqlite-wal"));
                let _ = fs::remove_file(dir.path().join("userdata/statev2.sqlite-shm"));
                let _ = fs::remove_file(rt);
            }
        }
        if !db.is_file() {
            init_portable_schema_db(&db);
        }
        assert!(db.is_file(), "template statev2.sqlite was not initialized");
        (dir, db)
    });
    path
}

fn fresh_portable_t3_env() -> (TempDir, T3Paths) {
    let dir = TempDir::new().expect("portable t3 env tempdir");
    let paths = T3Paths::from_base_dir(dir.path().to_path_buf());
    fs::create_dir_all(&paths.userdata_dir).unwrap();
    fs::create_dir_all(&paths.attachments_dir).unwrap();
    init_portable_schema_db(&paths.db_path);
    (dir, paths)
}

fn fresh_t3_env() -> (TempDir, T3Paths) {
    let dir = TempDir::new().expect("t3 env tempdir");
    let paths = T3Paths::from_base_dir(dir.path().to_path_buf());
    fs::create_dir_all(&paths.userdata_dir).unwrap();
    fs::create_dir_all(&paths.attachments_dir).unwrap();
    fs::copy(template_db_path(), &paths.db_path).expect("copy template statev2.sqlite");
    (dir, paths)
}

struct RichFixture {
    _root: TempDir,
    claude_cfg: ClaudeSourceConfig,
    workspace: PathBuf,
    transcript_path: PathBuf,
    scratch_file: PathBuf,
    session_id: String,
}

fn build_rich_claude_fixture() -> RichFixture {
    let root = TempDir::new().expect("fixture tempdir");
    let workspace = root.path().join("demo-project");
    fs::create_dir_all(workspace.join(".claude")).unwrap();

    // Per-project Claude settings + MCP config
    fs::write(
        workspace.join(".claude/settings.local.json"),
        serde_json::to_string_pretty(&json!({
            "model": "claude-opus-5-5",
            "effortLevel": "high",
            "permissions": { "defaultMode": "bypassPermissions" }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        workspace.join(".mcp.json"),
        serde_json::to_string_pretty(&json!({
            "mcpServers": {
                "local-tools": {
                    "command": "/usr/bin/env",
                    "args": ["echo", "mcp"],
                    "env": { "API_TOKEN": "secret-val" }
                },
                "t3-code": {
                    "command": "ignored-reserved"
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    // Scratchpad file in /tmp/claude-fixture-...
    let scratch_dir = root.path().join("scratchpad");
    fs::create_dir_all(&scratch_dir).unwrap();
    let scratch_file = scratch_dir.join("notes.txt");
    fs::write(&scratch_file, "initial scratchpad notes\n").unwrap();

    // Claude home layout
    let claude_home = root.path().join(".claude");
    let slug_dir = claude_home.join("projects/-demo-project");
    let session_id = "11111111-2222-3333-4444-555555555555".to_string();
    let sidecar_dir = slug_dir.join(&session_id);
    fs::create_dir_all(sidecar_dir.join("subagents")).unwrap();
    fs::create_dir_all(sidecar_dir.join("tool-results")).unwrap();
    fs::create_dir_all(slug_dir.join("memory")).unwrap();
    fs::create_dir_all(claude_home.join("file-history").join(&session_id)).unwrap();
    fs::create_dir_all(claude_home.join("plans")).unwrap();

    // Memory link, file-history, spilled tool result, plan file
    fs::write(
        slug_dir.join("memory/MEMORY.md"),
        "# Project Memory\nRemember X.\n",
    )
    .unwrap();
    fs::write(
        claude_home
            .join("file-history")
            .join(&session_id)
            .join("starter.json"),
        r#"{"by":"test"}"#,
    )
    .unwrap();
    let spilled_path = sidecar_dir.join("tool-results/toolu_spill.txt");
    fs::write(&spilled_path, "FULL SPILLED TOOL OUTPUT LINE 1\nLINE 2\n").unwrap();
    let plan_file = claude_home
        .join("plans")
        .join(format!("plan-{session_id}.md"));
    fs::write(&plan_file, "# Migration Plan\n1. Do A\n2. Do B\n").unwrap();

    // Subagent JSONL + meta.json
    let subagent_id = "sub001";
    fs::write(
        sidecar_dir.join(format!("subagents/agent-{subagent_id}.meta.json")),
        serde_json::to_string_pretty(&json!({
            "agentType": "code-reviewer",
            "description": "Inspect auth middleware",
            "toolUseId": "toolu_subagent_1",
            "pickedEffortModel": "claude-sonnet-5-6",
            "finished": true
        }))
        .unwrap(),
    )
    .unwrap();
    let subagent_lines = [
        json!({
            "type": "user", "uuid": "sub-u1", "parentUuid": null, "sessionId": session_id,
            "isSidechain": true, "cwd": workspace, "timestamp": "2026-12-25T10:01:00.000Z",
            "message": {"role": "user", "content": "Audit src/auth.rs for race conditions"}
        }),
        json!({
            "type": "assistant", "uuid": "sub-a1", "parentUuid": "sub-u1", "sessionId": session_id,
            "isSidechain": true, "cwd": workspace, "timestamp": "2026-12-25T10:01:05.000Z",
            "message": {
                "id": "msg_sub_1", "role": "assistant", "model": "claude-sonnet-5-6",
                "content": [{"type": "text", "text": "No race conditions found in src/auth.rs."}],
                "usage": {"input_tokens": 200, "output_tokens": 50}
            }
        }),
    ];
    fs::write(
        sidecar_dir.join(format!("subagents/agent-{subagent_id}.jsonl")),
        subagent_lines
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    // Main transcript JSONL with:
    // - Turn 1: user message with PNG image + CJK text + scratchpad path, thinking, Bash, Edit,
    //           TodoWrite, ExitPlanMode, Read (with spilled tool-result + image in tool_result),
    //           Agent subagent call, assistant message, token usage
    // - Compaction boundary (parentUuid: null, logicalParentUuid: a1) + Turn 2 after compaction
    // - Dead fork branch off u1 that must NOT leak into active chain!
    // - PR link + custom title + cost-state
    let png_b64 = BASE64.encode(TINY_PNG);
    let main_lines = [
        json!({
            "type": "user", "uuid": "u1", "parentUuid": null, "sessionId": session_id,
            "entrypoint": "cli", "cwd": workspace, "gitBranch": "feat/importer",
            "permissionMode": "bypassPermissions", "timestamp": "2026-12-25T10:00:00.000Z",
            "message": {
                "role": "user",
                "content": [
                    {"type": "text", "text": format!("Inspect 東京タワー screenshot and notes at {}", scratch_file.display())},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}}
                ]
            }
        }),
        // Abandoned dead branch off u1 (should be ignored by DAG active-chain resolver)
        json!({
            "type": "assistant", "uuid": "a1-dead-branch", "parentUuid": "u1", "sessionId": session_id,
            "entrypoint": "cli", "cwd": workspace, "timestamp": "2026-12-25T10:00:01.000Z",
            "message": {"id": "msg_dead", "role": "assistant", "model": "claude-opus-5-5", "content": [{"type": "text", "text": "DEAD BRANCH SHOULD NOT APPEAR"}]}
        }),
        // Active branch off u1
        json!({
            "type": "assistant", "uuid": "a1", "parentUuid": "u1", "sessionId": session_id,
            "entrypoint": "cli", "cwd": workspace, "effort": "high", "timestamp": "2026-12-25T10:00:05.000Z",
            "message": {
                "id": "msg_1", "role": "assistant", "model": "claude-opus-5-5",
                "content": [
                    {"type": "thinking", "thinking": "Checking files and running cargo check first.", "signature": "sig1"},
                    {"type": "tool_use", "id": "toolu_bash_1", "name": "Bash", "input": {"command": "git status -sb", "description": "Check git status"}},
                    {"type": "tool_use", "id": "toolu_edit_1", "name": "Edit", "input": {"file_path": "/demo/lib.rs", "old_string": "let x = 1;\n", "new_string": "let x = 2;\n"}},
                    {"type": "tool_use", "id": "toolu_todo_1", "name": "TodoWrite", "input": {"todos": [
                        {"id": "1", "content": "Audit code", "status": "completed"},
                        {"id": "2", "content": "Ship fix", "status": "in_progress"}
                    ]}},
                    {"type": "tool_use", "id": "toolu_plan_1", "name": "ExitPlanMode", "input": {"plan": "# Plan\nShip cleanly."}},
                    {"type": "tool_use", "id": "toolu_read_1", "name": "Read", "input": {"file_path": "/demo/big.log"}},
                    {"type": "tool_use", "id": "toolu_subagent_1", "name": "Agent", "input": {"description": "Inspect auth middleware", "prompt": "Audit src/auth.rs for race conditions", "subagent_type": "code-reviewer"}}
                ],
                "usage": {
                    "input_tokens": 1000,
                    "cache_read_input_tokens": 5000,
                    "cache_creation_input_tokens": 500,
                    "output_tokens": 400,
                    "output_tokens_details": {"thinking_tokens": 120}
                }
            }
        }),
        json!({
            "type": "user", "uuid": "tr1", "parentUuid": "a1", "sessionId": session_id,
            "entrypoint": "cli", "cwd": workspace, "timestamp": "2026-12-25T10:00:10.000Z",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_bash_1", "content": "## feat/importer"},
                    {"type": "tool_result", "tool_use_id": "toolu_edit_1", "content": "Updated /demo/lib.rs"},
                    {"type": "tool_result", "tool_use_id": "toolu_todo_1", "content": "Todos updated"},
                    {"type": "tool_result", "tool_use_id": "toolu_plan_1", "content": "Plan submitted"},
                    {"type": "tool_result", "tool_use_id": "toolu_read_1", "content": [
                        {"type": "text", "text": format!("<persisted-output>\nOutput too large. Full output saved to: {}\n</persisted-output>", spilled_path.display())},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}}
                    ]},
                    {"type": "tool_result", "tool_use_id": "toolu_subagent_1", "content": "No race conditions found in src/auth.rs."}
                ]
            }
        }),
        json!({
            "type": "assistant", "uuid": "a2", "parentUuid": "tr1", "sessionId": session_id,
            "entrypoint": "cli", "cwd": workspace, "timestamp": "2026-12-25T10:00:15.000Z",
            "message": {
                "id": "msg_2", "role": "assistant", "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "All checks passed and auth middleware is clean."}],
                "usage": {"input_tokens": 1200, "output_tokens": 80}
            }
        }),
        // Compaction boundary bridging via logicalParentUuid!
        json!({
            "type": "system", "subtype": "compact_boundary", "uuid": "cb1",
            "parentUuid": null, "logicalParentUuid": "a2", "sessionId": session_id,
            "entrypoint": "cli", "cwd": workspace, "timestamp": "2026-12-25T10:05:00.000Z",
            "compactMetadata": {"preTokens": 180000, "postTokens": 24000}
        }),
        json!({
            "type": "user", "uuid": "u2", "parentUuid": "cb1", "sessionId": session_id,
            "entrypoint": "cli", "cwd": workspace, "timestamp": "2026-12-25T10:05:05.000Z",
            "message": {"role": "user", "content": "Now summarize what changed."}
        }),
        json!({
            "type": "assistant", "uuid": "a3", "parentUuid": "u2", "sessionId": session_id,
            "entrypoint": "cli", "cwd": workspace, "timestamp": "2026-12-25T10:05:10.000Z",
            "message": {
                "id": "msg_3", "role": "assistant", "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "Updated lib.rs and verified auth middleware."}],
                "usage": {"input_tokens": 500, "output_tokens": 40}
            }
        }),
        json!({
            "type": "custom-title", "customTitle": "Rich Feature Import Test",
            "sessionId": session_id, "timestamp": "2026-12-25T10:05:12.000Z"
        }),
        json!({
            "type": "pr-link", "prNumber": 42, "prRepository": "example/demo-project",
            "prUrl": "https://github.com/example/demo-project/pull/42",
            "sessionId": session_id, "timestamp": "2026-12-25T10:05:13.000Z"
        }),
        json!({
            "type": "cost-state", "totalCostUSD": 0.42, "sessionId": session_id
        }),
    ];

    let transcript_path = slug_dir.join(format!("{session_id}.jsonl"));
    fs::write(
        &transcript_path,
        main_lines
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let claude_cfg = ClaudeSourceConfig::from_claude_home(claude_home);
    RichFixture {
        _root: root,
        claude_cfg,
        workspace,
        transcript_path,
        scratch_file,
        session_id,
    }
}

fn default_opts() -> PlanOptions {
    PlanOptions {
        include_t3_originated: false,
        explicit_selection: true,
        import_settings: true,
        import_artifacts: true,
    }
}

#[test]
fn full_fidelity_import_idempotency_incremental_update_and_real_t3_server_decode() {
    let (_t3_dir, paths) = fresh_t3_env();
    let fixture = build_rich_claude_fixture();
    let opts = default_opts();

    // Pass 1: Initial full-fidelity import.
    let session = load_session_from_path(&fixture.claude_cfg, &fixture.transcript_path).unwrap();
    assert_eq!(
        session.turns.len(),
        2,
        "compaction logicalParentUuid must preserve both turns"
    );
    assert_eq!(session.title, "Rich Feature Import Test");
    assert!(session.project_settings.is_some());

    let mut conn = open_readwrite(&paths).unwrap();
    let existing = ExistingT3State::load_summary(&conn).unwrap();
    let plan1 = plan_session(&session, &existing, &opts);
    assert!(matches!(plan1.action, PlanAction::Create));

    let res1 = apply_session(&mut conn, &paths, &session, &plan1, &opts, false).unwrap();
    assert_eq!(res1.effective_action, "created");
    assert!(res1.metrics.project_created);
    assert!(res1.metrics.thread_created);
    assert_eq!(res1.metrics.runs_written, 3); // 2 main runs + 1 subagent child run
    assert_eq!(res1.metrics.plans_written, 2); // todo_list + proposed_plan
    assert_eq!(res1.metrics.subagents_written, 1);
    assert_eq!(res1.metrics.child_threads_written, 1);
    assert_eq!(res1.metrics.attachments_written, 2); // user PNG + tool_result PNG
    assert!(res1.metrics.artifacts_copied >= 3); // scratchpad + tool-result + file-history + plan
    assert!(res1.metrics.settings_updated);

    // Dead branch must NOT exist in DB.
    let dead_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM orchestration_v2_projection_messages WHERE payload_json LIKE '%DEAD BRANCH%'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(dead_count, 0);

    // Spilled tool result must be hydrated inline.
    let hydrated: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM orchestration_v2_projection_turn_items WHERE payload_json LIKE '%FULL SPILLED TOOL OUTPUT%'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(hydrated, 1);

    // CJK FTS5 search index must match 東京!
    let cjk_hits: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM orchestration_v2_message_cjk_search WHERE orchestration_v2_message_cjk_search MATCH '東京'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert!(cjk_hits >= 1, "expected CJK FTS5 hit for 東京");

    // Verify per-project settings merged non-destructively and skipped reserved `t3-code`.
    let settings_val: Value =
        serde_json::from_str(&fs::read_to_string(&paths.settings_path).unwrap()).unwrap();
    let proj_ov = &settings_val["projectSettingsOverrides"][plan1.target_project_id.as_str()];
    assert_eq!(proj_ov["defaultModelSelection"]["model"], "claude-opus-5-5");
    assert_eq!(
        proj_ov["defaultRuntimeMode"], "approval-required",
        "project-interior settings.local.json must never grant full-access"
    );
    assert_eq!(
        proj_ov["mcpServers"]["local-tools"]["enabled"], false,
        "unapproved repo .mcp.json servers must default to enabled=false"
    );
    assert!(proj_ov["mcpServers"].get("t3-code").is_none());

    // Pass 2: Strict idempotency — ZERO mutations!
    let existing2 = ExistingT3State::load_summary(&conn).unwrap();
    let plan2 = plan_session(&session, &existing2, &opts);
    let res2 = apply_session(&mut conn, &paths, &session, &plan2, &opts, false).unwrap();
    assert_eq!(res2.effective_action, "noop");
    assert_eq!(
        res2.metrics.total_mutations(),
        0,
        "second apply must perform zero mutations, got {:?}",
        res2.metrics
    );

    // Pass 3: Incremental update — append Turn 3 + update scratchpad + simulate user renaming title in T3!
    conn.execute(
        "UPDATE orchestration_v2_projection_threads
         SET title = 'My Custom T3 Title',
             payload_json = json_set(payload_json, '$.title', 'My Custom T3 Title', '$.titleRenamed', json('true'))
         WHERE thread_id = ?1",
        [plan1.target_thread_id.as_str()],
    )
    .unwrap();

    fs::write(&fixture.scratch_file, "updated scratchpad notes v2\n").unwrap();
    let extra_lines = [
        json!({
            "type": "user", "uuid": "u3", "parentUuid": "a3", "sessionId": fixture.session_id,
            "entrypoint": "cli", "cwd": fixture.workspace, "timestamp": "2026-12-25T10:10:00.000Z",
            "message": {"role": "user", "content": "One more follow-up turn."}
        }),
        json!({
            "type": "assistant", "uuid": "a4", "parentUuid": "u3", "sessionId": fixture.session_id,
            "entrypoint": "cli", "cwd": fixture.workspace, "timestamp": "2026-12-25T10:10:05.000Z",
            "message": {
                "id": "msg_4", "role": "assistant", "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "Handled the follow-up cleanly."}],
                "usage": {"input_tokens": 300, "output_tokens": 25}
            }
        }),
    ];
    let mut existing_jsonl = fs::read_to_string(&fixture.transcript_path).unwrap();
    for line in &extra_lines {
        existing_jsonl.push_str(&serde_json::to_string(line).unwrap());
        existing_jsonl.push('\n');
    }
    fs::write(&fixture.transcript_path, existing_jsonl).unwrap();

    let session_v2 = load_session_from_path(&fixture.claude_cfg, &fixture.transcript_path).unwrap();
    assert_eq!(session_v2.turns.len(), 3);
    let existing3 = ExistingT3State::load_summary(&conn).unwrap();
    let plan3 = plan_session(&session_v2, &existing3, &opts);
    let res3 = apply_session(&mut conn, &paths, &session_v2, &plan3, &opts, false).unwrap();
    assert_eq!(res3.effective_action, "updated");
    assert_eq!(
        res3.metrics.runs_written, 1,
        "only new Turn 3 run should be written"
    );
    assert_eq!(
        res3.metrics.artifacts_copied, 1,
        "only modified scratchpad should be recopied"
    );

    // User-renamed title MUST be preserved across re-import!
    let preserved_title: String = conn
        .query_row(
            "SELECT title FROM orchestration_v2_projection_threads WHERE thread_id = ?1",
            [plan1.target_thread_id.as_str()],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(preserved_title, "My Custom T3 Title");

    // Built-in structural verifier must pass cleanly.
    let report = verify_imported_state(&conn, &paths).unwrap();
    assert!(report.is_clean(), "verify issues: {:?}", report.issues);
    assert_eq!(report.imported_threads, 1);
    assert_eq!(report.imported_subagent_threads, 1);
    assert_eq!(report.checked_attachments, 1); // user message image attachment

    drop(conn);

    // When a real `t3` binary is available on this host, boot `t3 serve` against this isolated
    // env and prove ZERO SchemaError! (Skipped cleanly on fresh machines / CI without `t3`.)
    if let Some(t3) = maybe_t3_bin() {
        let _live_lock = LIVE_T3_SERVER_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let port = pick_free_port();
        let srv_log = paths.base_dir.join("real-server.log");
        let log_file = fs::File::create(&srv_log).unwrap();
        let log_err = log_file.try_clone().unwrap();
        let srv = Command::new(&t3)
            .args(["serve", "--base-dir"])
            .arg(&paths.base_dir)
            .args(["--port", &port.to_string()])
            .env("T3CODE_HOME", &paths.base_dir)
            .env("SHELL", "/bin/sh")
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err))
            .spawn()
            .expect("spawn real t3 serve");

        struct KillOnDrop(std::process::Child);
        impl Drop for KillOnDrop {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let _srv_guard = KillOnDrop(srv);

        let rt = paths.userdata_dir.join("server-runtime.json");
        for _ in 0..120 {
            if rt.is_file() {
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        assert!(
            rt.is_file(),
            "real T3 server failed to boot; log:\n{}",
            fs::read_to_string(&srv_log).unwrap_or_default()
        );

        let show = Command::new(&t3)
            .args(["thread", "show", plan1.target_thread_id.as_str()])
            .env("T3CODE_HOME", &paths.base_dir)
            .output()
            .expect("run t3 thread show");
        let list = Command::new(&t3)
            .args(["thread", "list", "--project"])
            .arg(&fixture.workspace)
            .env("T3CODE_HOME", &paths.base_dir)
            .output()
            .expect("run t3 thread list");

        let _ = _srv_guard;

        let srv_log_txt = fs::read_to_string(&srv_log).unwrap_or_default();
        assert!(
            !srv_log_txt.contains("SchemaError")
                && !srv_log_txt.contains("ProjectionStoreSetupError"),
            "real T3 server logged schema error:\n{srv_log_txt}"
        );
        assert!(
            list.status.success(),
            "t3 thread list failed: {}",
            String::from_utf8_lossy(&list.stderr)
        );
        let show_stdout = String::from_utf8_lossy(&show.stdout);
        assert!(
            show.status.success(),
            "t3 thread show failed: {}",
            String::from_utf8_lossy(&show.stderr)
        );
        assert!(show_stdout.contains("My Custom T3 Title"));
        assert!(show_stdout.contains("Handled the follow-up cleanly."));
    }
}

#[test]
fn continued_t3_owned_deleted_and_live_lock_guards_protect_state() {
    let (_t3_dir, paths) = fresh_t3_env();
    let fixture = build_rich_claude_fixture();
    let opts = default_opts();
    let session = load_session_from_path(&fixture.claude_cfg, &fixture.transcript_path).unwrap();

    // 1. Exclusive server-owner.sqlite lock must block a second lock acquisition.
    {
        let _held = ServerOwnerLock::try_acquire(&paths).expect("first lock succeeds");
        let second = ServerOwnerLock::try_acquire(&paths);
        assert!(
            second.is_err(),
            "second exclusive lock must fail while server lock is held"
        );
    }

    // 2. Import session, then simulate T3 Code appending a native run (`Continued` state).
    let mut conn = open_readwrite(&paths).unwrap();
    let existing = ExistingT3State::load_summary(&conn).unwrap();
    let plan1 = plan_session(&session, &existing, &opts);
    apply_session(&mut conn, &paths, &session, &plan1, &opts, false).unwrap();

    let tid = thread_id(
        SourceKind::ClaudeCode,
        &NativeSessionId::new(&fixture.session_id).unwrap(),
    );
    conn.execute(
        "INSERT INTO orchestration_v2_projection_runs (
            run_id, thread_id, ordinal, provider, provider_thread_id, status,
            requested_at, completed_at, payload_json, provider_instance_id, model_anchor
         ) VALUES ('run:thread:native:ordinal:99', ?1, 99, 'claudeAgent', NULL, 'completed',
                   '2026-12-26T00:00:00.000Z', '2026-12-26T00:00:01.000Z', '{}', 'claudeAgent', 0)",
        [tid.as_str()],
    )
    .unwrap();

    let existing_cont = ExistingT3State::load_summary(&conn).unwrap();
    let plan_cont = plan_session(&session, &existing_cont, &opts);
    assert!(matches!(plan_cont.action, PlanAction::SkipContinued { .. }));
    let res_cont = apply_session(&mut conn, &paths, &session, &plan_cont, &opts, false).unwrap();
    assert_eq!(res_cont.effective_action, "skip:continued");
    assert_eq!(res_cont.metrics.total_mutations(), 0);

    // 3. Soft-deleted tombstone must return `SkipDeleted` and never resurrect.
    conn.execute(
        "UPDATE orchestration_v2_projection_threads SET deleted_at = '2026-12-26T01:00:00.000Z' WHERE thread_id = ?1",
        [tid.as_str()],
    )
    .unwrap();
    let existing_del = ExistingT3State::load_summary(&conn).unwrap();
    let plan_del = plan_session(&session, &existing_del, &opts);
    assert!(matches!(plan_del.action, PlanAction::SkipDeleted { .. }));

    // 4. Native ID owned only in `run_attempts` (dedup union!) must classify as `SkipT3Owned`.
    let (_t3_dir2, paths2) = fresh_t3_env();
    let conn2: Connection = open_readwrite(&paths2).unwrap();
    conn2
        .execute(
            "INSERT INTO orchestration_v2_projection_threads (
                thread_id, project_id, title, default_provider, runtime_mode, interaction_mode,
                active_provider_thread_id, created_at, updated_at, archived_at, deleted_at,
                payload_json, provider_instance_id, fork_run_ids_json
             ) VALUES ('native-t3-thread-1', 'proj-1', 'Native Thread', 'claudeAgent', 'full-access',
                       'default', NULL, '2026-12-25T00:00:00.000Z', '2026-12-25T00:00:00.000Z',
                       NULL, NULL, '{}', 'claudeAgent', NULL)",
            [],
        )
        .unwrap();
    conn2
        .execute(
            "INSERT INTO orchestration_v2_projection_run_attempts (
                attempt_id, thread_id, run_id, attempt_ordinal, root_node_id, provider,
                provider_thread_id, provider_turn_id, status, payload_json, provider_instance_id
             ) VALUES ('att-1', 'native-t3-thread-1', 'run-1', 1, 'node-1', 'claudeAgent',
                       'pt-1', NULL, 'completed', ?1, 'claudeAgent')",
            [serde_json::to_string(&json!({"nativeThreadId": fixture.session_id})).unwrap()],
        )
        .unwrap();
    let existing_owned = ExistingT3State::load_summary(&conn2).unwrap();
    let plan_owned = plan_session(&session, &existing_owned, &opts);
    assert!(matches!(plan_owned.action, PlanAction::SkipT3Owned { .. }));
}

#[test]
fn reviewer_regression_suite_multiblock_rewind_parallel_tools_and_guards() {
    let (_t3_dir, paths) = fresh_t3_env();
    let root = TempDir::new().unwrap();
    let ws = root.path().join("proj-reg");
    fs::create_dir_all(&ws).unwrap();

    // Two distinct scratchpads sharing the same basename `notes.md` (H10).
    let sc1 = root.path().join("scratchpad/a/notes.md");
    let sc2 = root.path().join("scratchpad/b/notes.md");
    fs::create_dir_all(sc1.parent().unwrap()).unwrap();
    fs::create_dir_all(sc2.parent().unwrap()).unwrap();
    fs::write(&sc1, "scratch A").unwrap();
    fs::write(&sc2, "scratch B").unwrap();

    // Disabled MCP in ~/.claude.json must stay disabled even when defined in .mcp.json (H7).
    fs::write(
        ws.join(".mcp.json"),
        serde_json::to_string_pretty(&json!({
            "mcpServers": {
                "muted-srv": { "command": "/bin/echo", "args": ["hi"] }
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let claude_home = root.path().join(".claude");
    let claude_json = root.path().join(".claude.json");
    let ws_canon = fs::canonicalize(&ws).unwrap();
    fs::write(
        &claude_json,
        serde_json::to_string_pretty(&json!({
            "projects": {
                ws_canon.to_string_lossy().to_string(): {
                    "disabledMcpjsonServers": ["muted-srv"]
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let sid = "22222222-3333-4444-5555-666666666666";
    let slug_dir = claude_home.join("projects/-proj-reg");
    let wf_sub_dir = slug_dir.join(sid).join("subagents/workflows/wf_1");
    fs::create_dir_all(&wf_sub_dir).unwrap();
    fs::write(
        wf_sub_dir.join("agent-nested1.jsonl"),
        format!(
            "{}\n{}\n",
            json!({"type":"user","uuid":"ns-u1","parentUuid":null,"sessionId":sid,"isSidechain":true,"cwd":ws,"timestamp":"2026-12-25T11:00:00.000Z","message":{"role":"user","content":"workflow step"}}),
            json!({"type":"assistant","uuid":"ns-a1","parentUuid":"ns-u1","sessionId":sid,"isSidechain":true,"cwd":ws,"timestamp":"2026-12-25T11:00:01.000Z","message":{"id":"ns-m1","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"workflow done"}]}})
        ),
    )
    .unwrap();

    // Realistic Claude Code multi-record-per-message transcript (C1, C3, H9, M13, M17):
    // - Shared `message.id = "msg_shared"` split across 4 separate JSONL records (each with b_idx=0!)
    // - Parallel tool calls: toolu_p1 (error off linear chain!), toolu_p2 (ok on linear chain), toolu_missing (no result -> interrupted!)
    // - Mid-turn queued_command attachment (H9)
    // - Repeated usage on shared message.id + second call usage (M13)
    let lines_v1 = [
        json!({
            "type": "user", "uuid": "u1", "parentUuid": null, "sessionId": sid,
            "entrypoint": "cli", "cwd": ws, "timestamp": "2026-12-25T11:00:00.000Z",
            "message": {"role": "user", "content": format!("Check {} and {}", sc1.display(), sc2.display())}
        }),
        // Record 1 of shared msg_shared: text block 1
        json!({
            "type": "assistant", "uuid": "a1_text1", "parentUuid": "u1", "sessionId": sid,
            "entrypoint": "cli", "cwd": ws, "timestamp": "2026-12-25T11:00:01.000Z",
            "message": {
                "id": "msg_shared", "role": "assistant", "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "FIRST TEXT BLOCK BEFORE TOOLS"}],
                "usage": {"input_tokens": 1000, "cache_read_input_tokens": 50000, "output_tokens": 100}
            }
        }),
        // Record 2 of shared msg_shared: sibling parallel tool_use 1 (off main chain!)
        json!({
            "type": "assistant", "uuid": "a1_tool1", "parentUuid": "a1_text1", "sessionId": sid,
            "entrypoint": "cli", "cwd": ws, "timestamp": "2026-12-25T11:00:02.000Z",
            "message": {
                "id": "msg_shared", "role": "assistant", "model": "claude-opus-5-5",
                "content": [{"type": "tool_use", "id": "toolu_p1", "name": "Bash", "input": {"command": "false"}}],
                "usage": {"input_tokens": 1000, "cache_read_input_tokens": 50000, "output_tokens": 100}
            }
        }),
        // Off-chain tool_result for toolu_p1 with is_error = true!
        json!({
            "type": "user", "uuid": "tr_p1", "parentUuid": "a1_tool1", "sessionId": sid,
            "entrypoint": "cli", "cwd": ws, "timestamp": "2026-12-25T11:00:03.000Z",
            "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_p1", "is_error": true, "content": "exit status 1"}]}
        }),
        // Record 3 of shared msg_shared: parallel tool_use 2 + tool_use 3 (missing result) on main chain
        json!({
            "type": "assistant", "uuid": "a1_tool2", "parentUuid": "a1_text1", "sessionId": sid,
            "entrypoint": "cli", "cwd": ws, "timestamp": "2026-12-25T11:00:02.500Z",
            "message": {
                "id": "msg_shared", "role": "assistant", "model": "claude-opus-5-5",
                "content": [
                    {"type": "tool_use", "id": "toolu_p2", "name": "Bash", "input": {"command": "echo ok"}},
                    {"type": "tool_use", "id": "toolu_missing", "name": "Bash", "input": {"command": "sleep 999"}}
                ],
                "usage": {"input_tokens": 1000, "cache_read_input_tokens": 50000, "output_tokens": 100}
            }
        }),
        // Mid-turn queued user prompt attachment (H9)
        json!({
            "type": "attachment", "uuid": "q1", "parentUuid": "a1_tool2", "sessionId": sid,
            "entrypoint": "cli", "cwd": ws, "timestamp": "2026-12-25T11:00:03.500Z",
            "attachment": {"type": "queued_command", "prompt": "Also check logs please"}
        }),
        json!({
            "type": "user", "uuid": "tr_p2", "parentUuid": "a1_tool2", "sessionId": sid,
            "entrypoint": "cli", "cwd": ws, "timestamp": "2026-12-25T11:00:04.000Z",
            "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_p2", "content": "ok"}]}
        }),
        // Record 4 of shared msg_shared: second text block with b_idx=0!
        json!({
            "type": "assistant", "uuid": "a1_text2", "parentUuid": "tr_p2", "sessionId": sid,
            "entrypoint": "cli", "cwd": ws, "timestamp": "2026-12-25T11:00:05.000Z",
            "message": {
                "id": "msg_shared", "role": "assistant", "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "SECOND TEXT BLOCK AFTER TOOLS"}],
                "usage": {"input_tokens": 2000, "cache_read_input_tokens": 51000, "output_tokens": 200}
            }
        }),
    ];

    let transcript = slug_dir.join(format!("{sid}.jsonl"));
    fs::write(
        &transcript,
        lines_v1
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let cfg = ClaudeSourceConfig::from_claude_home(claude_home);
    let opts = default_opts();
    let mut conn = open_readwrite(&paths).unwrap();

    // Pass 1
    let s1 = load_session_from_path(&cfg, &transcript).unwrap();
    let existing = ExistingT3State::load_summary(&conn).unwrap();
    let p1 = plan_session(&s1, &existing, &opts);
    let r1 = apply_session(&mut conn, &paths, &s1, &p1, &opts, false).unwrap();
    assert_eq!(r1.effective_action, "created");
    assert_eq!(
        r1.metrics.child_threads_written, 1,
        "nested workflow subagent must be imported"
    );
    assert_eq!(
        r1.metrics.artifacts_copied, 2,
        "both notes.md files must be copied without collision"
    );

    // C1: BOTH text blocks under shared msg_shared must exist!
    let msgs: Vec<String> = {
        let mut st = conn
            .prepare("SELECT json_extract(payload_json, '$.text') FROM orchestration_v2_projection_messages WHERE thread_id = ?1 AND role = 'assistant'")
            .unwrap();
        st.query_map([p1.target_thread_id.as_str()], |r| r.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect()
    };
    assert!(msgs.iter().any(|m| m.contains("FIRST TEXT BLOCK")));
    assert!(msgs.iter().any(|m| m.contains("SECOND TEXT BLOCK")));

    // C3: Off-chain parallel toolu_p1 must have status=failed + output, toolu_missing must be interrupted!
    let p1_row: (String, String) = conn
        .query_row(
            "SELECT status, json_extract(payload_json, '$.output') FROM orchestration_v2_projection_turn_items
             WHERE thread_id = ?1 AND json_extract(payload_json, '$.nativeItemRef.nativeId') = 'toolu_p1'",
            [p1.target_thread_id.as_str()],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!(p1_row, ("failed".to_string(), "exit status 1".to_string()));
    let missing_status: String = conn
        .query_row(
            "SELECT status FROM orchestration_v2_projection_turn_items
             WHERE thread_id = ?1 AND json_extract(payload_json, '$.nativeItemRef.nativeId') = 'toolu_missing'",
            [p1.target_thread_id.as_str()],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(missing_status, "interrupted");

    // H9: Queued user prompt must be imported!
    let queued_hits: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM orchestration_v2_projection_turn_items WHERE thread_id = ?1 AND payload_json LIKE '%Also check logs please%'",
            [p1.target_thread_id.as_str()],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(queued_hits, 1);

    // H7: Disabled MCP server must remain enabled=false!
    let settings_val: Value =
        serde_json::from_str(&fs::read_to_string(&paths.settings_path).unwrap()).unwrap();
    assert_eq!(
        settings_val["projectSettingsOverrides"][p1.target_project_id.as_str()]["mcpServers"]["muted-srv"]
            ["enabled"],
        json!(false)
    );

    // M13: usedTokens must reflect single-call context snapshot (<= maxTokens), NOT 4x repeated sum!
    let used_tokens: i64 = conn
        .query_row(
            "SELECT json_extract(payload_json, '$.tokenUsage.usedTokens') FROM orchestration_v2_projection_provider_turns WHERE thread_id = ?1",
            [p1.target_thread_id.as_str()],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(
        used_tokens, 53_200,
        "expected single-call snapshot (2000+51000+200), got {used_tokens}"
    );

    // Pass 2: ZERO mutations across EVERY counter!
    let ex2 = ExistingT3State::load_summary(&conn).unwrap();
    let p2 = plan_session(&s1, &ex2, &opts);
    let r2 = apply_session(&mut conn, &paths, &s1, &p2, &opts, false).unwrap();
    assert_eq!(r2.effective_action, "noop");
    assert_eq!(
        r2.metrics.total_mutations(),
        0,
        "pass 2 mutations: {:?}",
        r2.metrics
    );

    // H5 + H4 + M14 + C2:
    // - Mutate thread in T3 (link a PR with snapshot, switch model, advance updatedAt)
    // - Soft-delete the child subagent thread in T3 (H4)
    // - Delete original `/tmp`-like scratchpad `sc1` (M14)
    // - Rewind Turn 1 to a brand-new prompt UUID at ordinal 1 (C2!)
    conn.execute(
        "UPDATE orchestration_v2_projection_threads
         SET updated_at = '2026-12-26T12:00:00.000Z',
             payload_json = json_set(
               payload_json,
               '$.updatedAt', '2026-12-26T12:00:00.000Z',
               '$.modelSelection.model', 'claude-fable-5-2',
               '$.pullRequests', json('[{\"host\":\"github.com\",\"repository\":\"a/b\",\"number\":9,\"url\":\"https://github.com/a/b/pull/9\",\"source\":\"user\",\"linkedAt\":\"2026-12-26T12:00:00.000Z\",\"snapshot\":{\"state\":\"open\"},\"stack\":null}]')
             )
         WHERE thread_id = ?1",
        [p1.target_thread_id.as_str()],
    )
    .unwrap();
    conn.execute(
        "UPDATE orchestration_v2_projection_threads
         SET deleted_at = '2026-12-26T12:00:00.000Z'
         WHERE thread_id LIKE 't3-importer:v1:subagent-thread:%'",
        [],
    )
    .unwrap();
    fs::remove_file(&sc1).unwrap();

    // Rewound transcript (same ordinal 1, brand-new prompt UUID `u1_rewound`!)
    let lines_rewound = [
        json!({
            "type": "user", "uuid": "u1_rewound", "parentUuid": null, "sessionId": sid,
            "entrypoint": "cli", "cwd": ws, "timestamp": "2026-12-25T11:00:00.000Z",
            "message": {"role": "user", "content": "Rewound prompt text"}
        }),
        json!({
            "type": "assistant", "uuid": "a1_rewound", "parentUuid": "u1_rewound", "sessionId": sid,
            "entrypoint": "cli", "cwd": ws, "timestamp": "2026-12-25T11:00:10.000Z",
            "message": {"id": "msg_rewound", "role": "assistant", "model": "claude-opus-5-5", "content": [{"type": "text", "text": "Rewound answer"}]}
        }),
    ];
    fs::write(
        &transcript,
        lines_rewound
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let s_rewound = load_session_from_path(&cfg, &transcript).unwrap();
    let ex3 = ExistingT3State::load_summary(&conn).unwrap();
    let p3 = plan_session(&s_rewound, &ex3, &opts);
    let r3 = apply_session(&mut conn, &paths, &s_rewound, &p3, &opts, false).unwrap();
    assert_eq!(r3.effective_action, "updated");
    assert!(
        r3.metrics.stale_rows_pruned > 0,
        "old rewound run must be pruned cleanly"
    );

    // Verify H5: T3-added PR, model, and monotonic updatedAt survived re-apply!
    let thread_after: Value = serde_json::from_str(
        &conn
            .query_row(
                "SELECT payload_json FROM orchestration_v2_projection_threads WHERE thread_id = ?1",
                [p1.target_thread_id.as_str()],
                |r| r.get::<_, String>(0),
            )
            .unwrap(),
    )
    .unwrap();
    assert_eq!(thread_after["modelSelection"]["model"], "claude-fable-5-2");
    assert_eq!(thread_after["updatedAt"], "2026-12-26T12:00:00.000Z");
    assert_eq!(thread_after["pullRequests"][0]["snapshot"]["state"], "open");

    // Verify M14: previously copied scratchpads remain listed in the trailing notice even after sc1 vanished!
    let notice_msg: String = conn
        .query_row(
            "SELECT json_extract(payload_json, '$.message') FROM orchestration_v2_projection_turn_items
             WHERE thread_id = ?1 AND title = 'Imported session artifacts'",
            [p1.target_thread_id.as_str()],
            |r| r.get(0),
        )
        .unwrap_or_else(|_| {
            conn.query_row(
                "SELECT json_extract(payload_json, '$.message') FROM orchestration_v2_projection_turn_items
                 WHERE thread_id = ?1 AND json_extract(payload_json, '$.title') = 'Imported session artifacts'",
                [p1.target_thread_id.as_str()],
                |r| r.get(0),
            )
            .unwrap()
        });
    assert!(
        notice_msg.contains("notes.md"),
        "preserved scratchpad link vanished: {notice_msg}"
    );

    // Verify H8: soft-deleting the imported project and importing a new session in the same dir un-deletes it!
    conn.execute(
        "UPDATE projection_projects SET deleted_at = '2026-12-26T12:00:00.000Z' WHERE project_id = ?1",
        [p1.target_project_id.as_str()],
    )
    .unwrap();
    let sid2 = "33333333-4444-5555-6666-777777777777";
    let t2 = slug_dir.join(format!("{sid2}.jsonl"));
    fs::write(
        &t2,
        format!(
            "{}\n{}\n",
            json!({"type":"user","uuid":"u2","parentUuid":null,"sessionId":sid2,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-26T12:01:00.000Z","message":{"role":"user","content":"New session after project delete"}}),
            json!({"type":"assistant","uuid":"a2","parentUuid":"u2","sessionId":sid2,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-26T12:01:01.000Z","message":{"id":"m2","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"Hello again"}]}})
        ),
    )
    .unwrap();
    let s_new = load_session_from_path(&cfg, &t2).unwrap();
    let ex4 = ExistingT3State::load_summary(&conn).unwrap();
    let p4 = plan_session(&s_new, &ex4, &opts);
    apply_session(&mut conn, &paths, &s_new, &p4, &opts, false).unwrap();
    let proj_deleted: Option<String> = conn
        .query_row(
            "SELECT deleted_at FROM projection_projects WHERE project_id = ?1",
            [p4.target_project_id.as_str()],
            |r| r.get(0),
        )
        .unwrap();
    assert!(
        proj_deleted.is_none(),
        "imported project must be live (not deleted) for new thread"
    );

    // Final built-in verifier must pass cleanly!
    let vr = verify_imported_state(&conn, &paths).unwrap();
    assert!(
        vr.is_clean(),
        "verify issues after rewind & guards: {:?}",
        vr.issues
    );
}

#[test]
fn round2_regression_stale_updates_synthetic_model_missing_parent_and_mcp_names() {
    let (_t3_dir, paths) = fresh_t3_env();
    let root = TempDir::new().unwrap();
    let ws = root.path().join("proj-r2");
    fs::create_dir_all(&ws).unwrap();

    // Invalid uppercase MCP server name `Context7` must be skipped, while `good-mcp` is kept.
    let claude_home = root.path().join(".claude");
    let claude_json = root.path().join(".claude.json");
    let ws_canon = fs::canonicalize(&ws).unwrap();
    fs::write(
        &claude_json,
        serde_json::to_string_pretty(&json!({
            "projects": {
                ws_canon.to_string_lossy().to_string(): {
                    "disabledMcpServers": ["Context7", "good-mcp"]
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let sid = "44444444-5555-6666-7777-888888888888";
    let slug_dir = claude_home.join("projects/-proj-r2");
    let sub_dir = slug_dir.join(sid).join("subagents");
    fs::create_dir_all(&sub_dir).unwrap();
    fs::write(
        sub_dir.join("agent-bg1.meta.json"),
        serde_json::to_string(
            &json!({"description":"bg worker","toolUseId":"toolu_bg1","finished":false}),
        )
        .unwrap(),
    )
    .unwrap();
    let sub_jsonl = sub_dir.join("agent-bg1.jsonl");
    fs::write(
        &sub_jsonl,
        format!(
            "{}\n",
            json!({"type":"user","uuid":"bg-u1","parentUuid":null,"sessionId":sid,"isSidechain":true,"cwd":ws,"timestamp":"2026-12-25T12:00:01.000Z","message":{"role":"user","content":"work in background"}})
        ),
    )
    .unwrap();

    // Pass 1:
    // - Turn 1 has a Bash tool WITHOUT result yet (interrupted), a subagent WITHOUT final answer yet,
    //   an answer "OLD answer", a `<synthetic>` trailing error record (must NOT poison model!),
    //   an array-typed queued_command prompt, and a broken parentUuid between u1 -> a_after_gap!
    let transcript = slug_dir.join(format!("{sid}.jsonl"));
    let v1 = [
        json!({"type":"user","uuid":"u1","parentUuid":null,"sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T12:00:00.000Z","message":{"role":"user","content":"Run check"}}),
        json!({"type":"assistant","uuid":"a1","parentUuid":"u1","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T12:00:01.000Z","message":{"id":"m1","role":"assistant","model":"claude-opus-5-5","content":[
            {"type":"tool_use","id":"toolu_late","name":"Bash","input":{"command":"echo late"}},
            {"type":"tool_use","id":"toolu_bg1","name":"Agent","input":{"description":"bg worker","prompt":"work in background"}}
        ]}}),
        json!({"type":"attachment","uuid":"q_arr","parentUuid":"a1","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T12:00:02.000Z","attachment":{"type":"queued_command","prompt":[{"type":"text","text":"Array queued prompt"}]}}),
        // Broken parentUuid `"missing-uuid-999"` must bridge to earlier records and warn!
        json!({"type":"assistant","uuid":"a2","parentUuid":"missing-uuid-999","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T12:00:03.000Z","message":{"id":"m2","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"OLD answer"}]}}),
        // Trailing synthetic API error with model "<synthetic>" must NOT become thread model!
        json!({"type":"assistant","uuid":"a_syn","parentUuid":"a2","sessionId":sid,"entrypoint":"cli","cwd":ws,"isApiErrorMessage":true,"timestamp":"2026-12-25T12:00:04.000Z","message":{"id":"m_syn","role":"assistant","model":"<synthetic>","content":[{"type":"text","text":"rate limit"}]}}),
    ];
    fs::write(
        &transcript,
        v1.iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let cfg = ClaudeSourceConfig::from_claude_home(claude_home);
    let opts = default_opts();
    let mut conn = open_readwrite(&paths).unwrap();

    let s1 = load_session_from_path(&cfg, &transcript).unwrap();
    assert_eq!(
        s1.model_selection.model, "claude-opus-5-5",
        "<synthetic> must be ignored"
    );
    assert!(
        s1.warnings.iter().any(|w| w.contains("missing parentUuid")),
        "missing parentUuid must emit warning"
    );
    assert_eq!(s1.turns.len(), 1);

    let ex1 = ExistingT3State::load_summary(&conn).unwrap();
    let p1 = plan_session(&s1, &ex1, &opts);
    apply_session(&mut conn, &paths, &s1, &p1, &opts, false).unwrap();

    // Verify invalid `Context7` was filtered out of settings.json while `good-mcp` survived!
    let sv: Value =
        serde_json::from_str(&fs::read_to_string(&paths.settings_path).unwrap()).unwrap();
    let mcps = &sv["projectSettingsOverrides"][p1.target_project_id.as_str()]["mcpServers"];
    assert!(mcps.get("Context7").is_none());
    assert_eq!(mcps["good-mcp"]["enabled"], json!(false));

    // Verify array-typed queued prompt was imported!
    let q_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM orchestration_v2_projection_turn_items WHERE thread_id = ?1 AND payload_json LIKE '%Array queued prompt%'",
            [p1.target_thread_id.as_str()],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(q_count, 1);

    // Pass 2 (same run IDs, SAME item count, SAME title!):
    // - Late tool result arrives for `toolu_late`
    // - `a2` answer changes from "OLD answer" -> "NEW answer"
    // - Background subagent finishes with assistant reply
    // - New PR link arrives!
    fs::write(
        &sub_jsonl,
        format!(
            "{}\n{}\n",
            json!({"type":"user","uuid":"bg-u1","parentUuid":null,"sessionId":sid,"isSidechain":true,"cwd":ws,"timestamp":"2026-12-25T12:00:01.000Z","message":{"role":"user","content":"work in background"}}),
            json!({"type":"assistant","uuid":"bg-a1","parentUuid":"bg-u1","sessionId":sid,"isSidechain":true,"cwd":ws,"timestamp":"2026-12-25T12:00:05.000Z","message":{"id":"bg-m1","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"BG FINAL REPORT"}]}})
        ),
    )
    .unwrap();
    let v2 = [
        json!({"type":"user","uuid":"u1","parentUuid":null,"sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T12:00:00.000Z","message":{"role":"user","content":"Run check"}}),
        json!({"type":"assistant","uuid":"a1","parentUuid":"u1","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T12:00:01.000Z","message":{"id":"m1","role":"assistant","model":"claude-opus-5-5","content":[
            {"type":"tool_use","id":"toolu_late","name":"Bash","input":{"command":"echo late"}},
            {"type":"tool_use","id":"toolu_bg1","name":"Agent","input":{"description":"bg worker","prompt":"work in background"}}
        ]}}),
        json!({"type":"user","uuid":"tr_late","parentUuid":"a1","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T12:00:02.000Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_late","content":"LATE OUTPUT ARRIVED"}]}}),
        json!({"type":"attachment","uuid":"q_arr","parentUuid":"a1","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T12:00:02.000Z","attachment":{"type":"queued_command","prompt":[{"type":"text","text":"Array queued prompt"}]}}),
        json!({"type":"assistant","uuid":"a2","parentUuid":"tr_late","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T12:00:03.000Z","message":{"id":"m2","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"NEW answer"}]}}),
        json!({"type":"assistant","uuid":"a_syn","parentUuid":"a2","sessionId":sid,"entrypoint":"cli","cwd":ws,"isApiErrorMessage":true,"timestamp":"2026-12-25T12:00:04.000Z","message":{"id":"m_syn","role":"assistant","model":"<synthetic>","content":[{"type":"text","text":"rate limit"}]}}),
        json!({"type":"pr-link","prNumber":77,"prRepository":"org/r2","prUrl":"https://github.com/org/r2/pull/77","sessionId":sid,"timestamp":"2026-12-25T12:00:06.000Z"}),
    ];
    fs::write(
        &transcript,
        v2.iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let s2 = load_session_from_path(&cfg, &transcript).unwrap();
    let ex2 = ExistingT3State::load_summary(&conn).unwrap();
    let p2 = plan_session(&s2, &ex2, &opts);
    let r2 = apply_session(&mut conn, &paths, &s2, &p2, &opts, false).unwrap();
    assert_eq!(r2.effective_action, "updated");

    // 1. Late tool result updated status -> completed + output!
    let late: (String, String) = conn
        .query_row(
            "SELECT status, json_extract(payload_json, '$.output') FROM orchestration_v2_projection_turn_items
             WHERE thread_id = ?1 AND json_extract(payload_json, '$.nativeItemRef.nativeId') = 'toolu_late'",
            [p1.target_thread_id.as_str()],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!(
        late,
        ("completed".to_string(), "LATE OUTPUT ARRIVED".to_string())
    );

    // 2. Regenerated answer updated to "NEW answer"!
    let new_ans: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM orchestration_v2_projection_messages WHERE thread_id = ?1 AND payload_json LIKE '%NEW answer%'",
            [p1.target_thread_id.as_str()],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(new_ans, 1);

    // 3. Growing subagent final report landed in both parent subagent row & child thread!
    let bg_parent: String = conn
        .query_row(
            "SELECT json_extract(payload_json, '$.result') FROM orchestration_v2_projection_subagents WHERE thread_id = ?1",
            [p1.target_thread_id.as_str()],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(bg_parent, "BG FINAL REPORT");

    // 4. New PR link landed on thread!
    let pr_url: String = conn
        .query_row(
            "SELECT json_extract(payload_json, '$.pullRequests[0].url') FROM orchestration_v2_projection_threads WHERE thread_id = ?1",
            [p1.target_thread_id.as_str()],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(pr_url, "https://github.com/org/r2/pull/77");

    // Pass 3: Exercises the FULL write path (no shortcut!) and achieves exact 0 mutations!
    let ex3 = ExistingT3State::load_summary(&conn).unwrap();
    let p3 = plan_session(&s2, &ex3, &opts);
    let r3 = apply_session(&mut conn, &paths, &s2, &p3, &opts, false).unwrap();
    assert_eq!(r3.effective_action, "noop");
    assert_eq!(
        r3.metrics.total_mutations(),
        0,
        "pass 3 mutations: {:?}",
        r3.metrics
    );

    let vr = verify_imported_state(&conn, &paths).unwrap();
    assert!(vr.is_clean(), "verify issues: {:?}", vr.issues);
}

#[test]
fn round3_run_shift_referential_integrity_for_subagents_plans_and_provider_turns() {
    let (_t3_dir, paths) = fresh_t3_env();
    let root = TempDir::new().unwrap();
    let ws = root.path().join("proj-r3");
    fs::create_dir_all(&ws).unwrap();

    let sid = "55555555-6666-7777-8888-999999999999";
    let claude_home = root.path().join(".claude");
    let slug_dir = claude_home.join("projects/-proj-r3");
    let sub_dir = slug_dir.join(sid).join("subagents");
    fs::create_dir_all(&sub_dir).unwrap();

    // Unmatched subagent (no toolUseId in parent): attaches to the LAST turn!
    // When Turn 2 is appended, this subagent moves from Run 1 -> Run 2.
    fs::write(
        sub_dir.join("agent-orphan1.jsonl"),
        format!(
            "{}\n{}\n",
            json!({"type":"user","uuid":"o-u1","parentUuid":null,"sessionId":sid,"isSidechain":true,"cwd":ws,"timestamp":"2026-12-25T13:00:01.000Z","message":{"role":"user","content":"bg check"}}),
            json!({"type":"assistant","uuid":"o-a1","parentUuid":"o-u1","sessionId":sid,"isSidechain":true,"cwd":ws,"timestamp":"2026-12-25T13:00:02.000Z","message":{"id":"o-m1","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"bg done"}]}})
        ),
    )
    .unwrap();

    let transcript = slug_dir.join(format!("{sid}.jsonl"));

    // Pass 1: 1 turn with TodoWrite (`toolu_todo_shift`) + unmatched subagent on Turn 1.
    let v1 = [
        json!({"type":"user","uuid":"u1","parentUuid":null,"sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T13:00:00.000Z","message":{"role":"user","content":"First prompt"}}),
        json!({"type":"assistant","uuid":"a1","parentUuid":"u1","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T13:00:01.000Z","message":{"id":"m1","role":"assistant","model":"claude-opus-5-5","content":[
            {"type":"tool_use","id":"toolu_todo_shift","name":"TodoWrite","input":{"todos":[{"id":"1","content":"Step one","status":"in_progress"}]}}
        ]}}),
        json!({"type":"user","uuid":"tr1","parentUuid":"a1","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T13:00:02.000Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_todo_shift","content":"ok"}]}}),
    ];
    fs::write(
        &transcript,
        v1.iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let cfg = ClaudeSourceConfig::from_claude_home(claude_home);
    let opts = default_opts();
    let mut conn = open_readwrite(&paths).unwrap();

    let s1 = load_session_from_path(&cfg, &transcript).unwrap();
    let ex1 = ExistingT3State::load_summary(&conn).unwrap();
    let p1 = plan_session(&s1, &ex1, &opts);
    apply_session(&mut conn, &paths, &s1, &p1, &opts, false).unwrap();

    let old_owner_node: String = conn
        .query_row(
            "SELECT owner_node_id FROM orchestration_v2_projection_provider_threads WHERE thread_id LIKE 't3-importer:v1:subagent-thread:%'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let old_plan_run: String = conn
        .query_row(
            "SELECT run_id FROM orchestration_v2_projection_plans WHERE thread_id = ?1",
            [p1.target_thread_id.as_str()],
            |r| r.get(0),
        )
        .unwrap();

    // Pass 2: Prepend an earlier turn `u0` AND append Turn 2 so:
    // - `toolu_todo_shift` shifts from Run 1 -> Run 2 (new run_id, node_id, provider_turn_id!)
    // - unmatched subagent shifts from Run 1 -> Run 3 (new parent node_id!)
    let v2 = [
        json!({"type":"user","uuid":"u0","parentUuid":null,"sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T12:59:00.000Z","message":{"role":"user","content":"Earlier prompt"}}),
        json!({"type":"assistant","uuid":"a0","parentUuid":"u0","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T12:59:10.000Z","message":{"id":"m0","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"Earlier reply"}]}}),
        json!({"type":"user","uuid":"u1","parentUuid":"a0","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T13:00:00.000Z","message":{"role":"user","content":"First prompt"}}),
        json!({"type":"assistant","uuid":"a1","parentUuid":"u1","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T13:00:01.000Z","message":{"id":"m1","role":"assistant","model":"claude-opus-5-5","content":[
            {"type":"tool_use","id":"toolu_todo_shift","name":"TodoWrite","input":{"todos":[{"id":"1","content":"Step one","status":"completed"}]}}
        ]}}),
        json!({"type":"user","uuid":"tr1","parentUuid":"a1","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T13:00:02.000Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_todo_shift","content":"ok"}]}}),
        json!({"type":"user","uuid":"u2","parentUuid":"tr1","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T13:01:00.000Z","message":{"role":"user","content":"Follow up"}}),
        json!({"type":"assistant","uuid":"a2","parentUuid":"u2","sessionId":sid,"entrypoint":"cli","cwd":ws,"timestamp":"2026-12-25T13:01:05.000Z","message":{"id":"m2","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"All done"}]}}),
    ];
    fs::write(
        &transcript,
        v2.iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let s2 = load_session_from_path(&cfg, &transcript).unwrap();
    let ex2 = ExistingT3State::load_summary(&conn).unwrap();
    let p2 = plan_session(&s2, &ex2, &opts);
    apply_session(&mut conn, &paths, &s2, &p2, &opts, false).unwrap();

    let new_owner_node: String = conn
        .query_row(
            "SELECT owner_node_id FROM orchestration_v2_projection_provider_threads WHERE thread_id LIKE 't3-importer:v1:subagent-thread:%'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let new_fork_node: String = conn
        .query_row(
            "SELECT json_extract(payload_json, '$.forkedFrom.nodeId') FROM orchestration_v2_projection_threads WHERE thread_id LIKE 't3-importer:v1:subagent-thread:%'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let new_plan_run: String = conn
        .query_row(
            "SELECT run_id FROM orchestration_v2_projection_plans WHERE thread_id = ?1",
            [p1.target_thread_id.as_str()],
            |r| r.get(0),
        )
        .unwrap();

    assert_ne!(
        old_owner_node, new_owner_node,
        "subagent owner_node_id must move to new run node"
    );
    assert_eq!(
        new_owner_node, new_fork_node,
        "child forkedFrom.nodeId must match owner_node_id"
    );
    assert_ne!(
        old_plan_run, new_plan_run,
        "plan run_id must update when shifted across runs"
    );

    // Built-in verifier now explicitly checks ALL 5 dangling-reference invariants!
    let vr = verify_imported_state(&conn, &paths).unwrap();
    assert!(
        vr.is_clean(),
        "verify caught dangling refs after run shift: {:?}",
        vr.issues
    );

    // Pass 3: full write path must report exact 0 mutations!
    let ex3 = ExistingT3State::load_summary(&conn).unwrap();
    let p3 = plan_session(&s2, &ex3, &opts);
    let r3 = apply_session(&mut conn, &paths, &s2, &p3, &opts, false).unwrap();
    assert_eq!(r3.effective_action, "noop");
    assert_eq!(
        r3.metrics.total_mutations(),
        0,
        "pass 3 mutations: {:?}",
        r3.metrics
    );
}

#[test]
fn online_apply_against_live_t3_server_backup_and_in_tx_race_guards() {
    // Part A: In-transaction TOCTOU race guards (stale plan vs concurrent T3 writes).
    {
        let (_t3_dir, paths) = fresh_t3_env();
        let fixture = build_rich_claude_fixture();
        let opts = default_opts();
        let session =
            load_session_from_path(&fixture.claude_cfg, &fixture.transcript_path).unwrap();

        // Guard 1: Stale `Create` plan when T3 concurrently adopted the native session ID.
        let mut conn = open_readwrite(&paths).unwrap();
        let stale_existing = ExistingT3State::load_summary(&conn).unwrap();
        let stale_plan = plan_session(&session, &stale_existing, &opts);
        assert!(matches!(stale_plan.action, PlanAction::Create));

        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads (
                thread_id, project_id, title, default_provider, runtime_mode, interaction_mode,
                active_provider_thread_id, created_at, updated_at, archived_at, deleted_at,
                payload_json, provider_instance_id, fork_run_ids_json
             ) VALUES ('native-race-thread', 'proj-native', 'Native Race', 'claudeAgent', 'full-access',
                       'default', 'pt-race', '2026-12-26T00:00:00.000Z', '2026-12-26T00:00:00.000Z',
                       NULL, NULL, '{}', 'claudeAgent', NULL)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO orchestration_v2_projection_provider_threads (
                provider_thread_id, thread_id, provider_session_id, owner_node_id, provider,
                status, updated_at, payload_json, provider_instance_id
             ) VALUES ('pt-race', 'native-race-thread', 'ps-race', NULL, 'claudeAgent',
                       'ready', '2026-12-26T00:00:00.000Z', ?1, 'claudeAgent')",
            [serde_json::to_string(&json!({
                "nativeThreadRef": {"driver": "claudeAgent", "nativeId": fixture.session_id, "strength": "strong"}
            }))
            .unwrap()],
        )
        .unwrap();

        let raced_res =
            apply_session(&mut conn, &paths, &session, &stale_plan, &opts, false).unwrap();
        assert_eq!(raced_res.effective_action, "skipped_t3_owned");
        assert_eq!(raced_res.metrics.total_mutations(), 0);
        let imported_cnt: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM orchestration_v2_projection_threads WHERE thread_id LIKE 't3-importer:%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            imported_cnt, 0,
            "raced create must insert zero importer rows"
        );
    }

    {
        let (_t3_dir, paths) = fresh_t3_env();
        let fixture = build_rich_claude_fixture();
        let opts = default_opts();
        let session =
            load_session_from_path(&fixture.claude_cfg, &fixture.transcript_path).unwrap();
        let mut conn = open_readwrite(&paths).unwrap();

        // Guard 2: Stale `Create` plan when T3 concurrently created a project for the same workspace_root.
        let stale_existing = ExistingT3State::load_summary(&conn).unwrap();
        let stale_plan = plan_session(&session, &stale_existing, &opts);
        assert!(stale_plan.create_project);

        let ws_str = fixture.workspace.to_string_lossy().to_string();
        conn.execute(
            "INSERT INTO projection_projects (
                project_id, title, workspace_root, scripts_json, created_at, updated_at, deleted_at,
                auto_pull, has_custom_title, tracked_folders_json
             ) VALUES ('native-concurrent-proj', 'Concurrent Proj', ?1, '[]',
                       '2026-12-26T00:00:00.000Z', '2026-12-26T00:00:00.000Z', NULL, 0, 0, '[]')",
            [&ws_str],
        )
        .unwrap();

        let created =
            apply_session(&mut conn, &paths, &session, &stale_plan, &opts, false).unwrap();
        assert_eq!(created.effective_action, "created");
        assert_eq!(
            created.plan.target_project_id.as_str(),
            "native-concurrent-proj",
            "must adopt concurrently created live project instead of duplicating"
        );
        assert!(!created.metrics.project_created);
        let proj_cnt: i64 = conn
            .query_row("SELECT COUNT(*) FROM projection_projects", [], |r| r.get(0))
            .unwrap();
        assert_eq!(proj_cnt, 1, "no duplicate project row should exist");

        // Guard 3: Stale `Update` plan when an active (`running`) run exists on the thread.
        let ex_after = ExistingT3State::load_summary(&conn).unwrap();
        let stale_update = plan_session(&session, &ex_after, &opts);
        assert!(matches!(stale_update.action, PlanAction::Update { .. }));
        conn.execute(
            "UPDATE orchestration_v2_projection_runs SET status = 'running' WHERE thread_id = ?1",
            [created.plan.target_thread_id.as_str()],
        )
        .unwrap();
        let active_res =
            apply_session(&mut conn, &paths, &session, &stale_update, &opts, false).unwrap();
        assert_eq!(active_res.effective_action, "skipped_active_run");
        assert_eq!(active_res.metrics.total_mutations(), 0);
    }

    // Part B: End-to-end ONLINE import while a REAL `t3 serve` process is actively running!
    let Some(t3) = maybe_t3_bin() else {
        return;
    };
    let _live_lock = LIVE_T3_SERVER_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (_t3_dir, paths) = fresh_t3_env();
    let fixture = build_rich_claude_fixture();
    let backup_root = TempDir::new().unwrap();
    let extra_proj = TempDir::new().unwrap();
    let _ = Command::new("git")
        .args(["init", "-q"])
        .current_dir(extra_proj.path())
        .status();

    let port = pick_free_port();
    let srv_log = paths.base_dir.join("t3-serve-online.log");
    let log_file = fs::File::create(&srv_log).unwrap();
    let log_file_err = log_file.try_clone().unwrap();

    let srv = Command::new(&t3)
        .args([
            "serve",
            "--base-dir",
            paths.base_dir.to_str().unwrap(),
            "--port",
            &port.to_string(),
        ])
        .env("T3CODE_HOME", &paths.base_dir)
        .env("SHELL", "/bin/sh")
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_file_err))
        .spawn()
        .expect("spawn live t3 serve");

    struct KillOnDrop(std::process::Child);
    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let _guard_srv = KillOnDrop(srv);

    let runtime_json = paths.userdata_dir.join("server-runtime.json");
    let mut ready = false;
    for _ in 0..160 {
        if runtime_json.is_file() && ServerOwnerLock::try_acquire(&paths).is_err() {
            ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    assert!(
        ready,
        "live t3 serve did not become ready with locked server-owner.sqlite; log:\n{}",
        fs::read_to_string(&srv_log).unwrap_or_default()
    );

    // Verify ApplySessionGuard detects Online mode automatically and refuses --offline-only.
    let guard = ApplySessionGuard::acquire(&paths, false).unwrap();
    assert_eq!(guard.mode(), ApplyMode::Online);
    assert!(ApplySessionGuard::acquire(&paths, true).is_err());

    let bin = env!("CARGO_BIN_EXE_t3-importer");

    // 1. CLI `--offline-only` must fail cleanly while server is running.
    let offline_out = Command::new(bin)
        .args([
            "--t3-home",
            paths.base_dir.to_str().unwrap(),
            "--claude-home",
            fixture.claude_cfg.claude_home.to_str().unwrap(),
            "apply",
            "--offline-only",
            "--file",
            fixture.transcript_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !offline_out.status.success(),
        "--offline-only must refuse while live server holds lock"
    );

    // 2. CLI Pass 1 ONLINE with live WAL-safe `--backup` while `t3 serve` is running!
    let pass1 = Command::new(bin)
        .args([
            "--t3-home",
            paths.base_dir.to_str().unwrap(),
            "--claude-home",
            fixture.claude_cfg.claude_home.to_str().unwrap(),
            "--json",
            "apply",
            "--backup",
            backup_root.path().to_str().unwrap(),
            "--file",
            fixture.transcript_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pass1.status.success(),
        "online apply pass 1 failed: {}",
        String::from_utf8_lossy(&pass1.stderr)
    );
    let p1_json: Value = serde_json::from_slice(&pass1.stdout).unwrap();
    assert_eq!(p1_json["mode"], "online");
    assert_eq!(p1_json["created"], 1);
    assert_eq!(p1_json["failed"], 0);
    assert_eq!(
        p1_json["results"][0]["live_notified"], true,
        "online Pass 1 must notify the running T3 server live"
    );
    let backup_dir_str = p1_json["backup_dir"]
        .as_str()
        .expect("backup_dir should be set");
    let backup_db = Path::new(backup_dir_str).join("statev2.sqlite");
    assert!(backup_db.is_file(), "online backup DB must exist");
    assert!(
        !Path::new(backup_dir_str)
            .join("statev2.sqlite-shm")
            .exists(),
        "online backup must not copy -shm"
    );

    // 3. Query the SAME ALREADY-RUNNING `t3 serve` WITHOUT RESTARTING IT!
    let tid = thread_id(
        SourceKind::ClaudeCode,
        &NativeSessionId::new(&fixture.session_id).unwrap(),
    );
    let list_out = Command::new(&t3)
        .args([
            "thread",
            "list",
            "--project",
            fixture.workspace.to_str().unwrap(),
        ])
        .env("T3CODE_HOME", &paths.base_dir)
        .output()
        .unwrap();
    assert!(
        list_out.status.success(),
        "live t3 thread list failed: {}",
        String::from_utf8_lossy(&list_out.stderr)
    );
    let list_stdout = String::from_utf8_lossy(&list_out.stdout);
    assert!(
        list_stdout.contains("Rich Feature Import Test"),
        "live t3 server must immediately see online-imported thread without restart; got:\n{list_stdout}"
    );

    let show_out = Command::new(&t3)
        .args(["thread", "show", tid.as_str()])
        .env("T3CODE_HOME", &paths.base_dir)
        .output()
        .unwrap();
    assert!(
        show_out.status.success(),
        "live t3 thread show failed: {}",
        String::from_utf8_lossy(&show_out.stderr)
    );

    // 4. Pass 2 ONLINE idempotency (strict 0 mutations while `t3 serve` is still live).
    let pass2 = Command::new(bin)
        .args([
            "--t3-home",
            paths.base_dir.to_str().unwrap(),
            "--claude-home",
            fixture.claude_cfg.claude_home.to_str().unwrap(),
            "--json",
            "apply",
            "--file",
            fixture.transcript_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pass2.status.success(),
        "online apply pass 2 failed: {}",
        String::from_utf8_lossy(&pass2.stderr)
    );
    let p2_json: Value = serde_json::from_slice(&pass2.stdout).unwrap();
    assert_eq!(p2_json["mode"], "online");
    assert_eq!(p2_json["noop"], 1);
    assert_eq!(p2_json["created"], 0);
    assert_eq!(p2_json["updated"], 0);
    assert!(
        p2_json["results"][0]["live_notified"].is_null(),
        "noop Pass 2 must not trigger live notify writes"
    );

    // 5. Append a new turn to Claude JSONL and run Pass 3 ONLINE -> verify SAME live server sees it!
    let ws_str = fixture.workspace.to_string_lossy().to_string();
    let extra_turn = format!(
        "{}\n{}\n",
        serde_json::to_string(&json!({
            "type": "user",
            "uuid": "u-online-3",
            "parentUuid": "a2",
            "sessionId": fixture.session_id,
            "entrypoint": "cli",
            "cwd": ws_str,
            "timestamp": "2026-12-26T00:05:00.000Z",
            "message": { "role": "user", "content": "Online incremental turn prompt" }
        }))
        .unwrap(),
        serde_json::to_string(&json!({
            "type": "assistant",
            "uuid": "a-online-3",
            "parentUuid": "u-online-3",
            "sessionId": fixture.session_id,
            "entrypoint": "cli",
            "cwd": ws_str,
            "timestamp": "2026-12-26T00:05:05.000Z",
            "message": {
                "id": "msg-online-3",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [{ "type": "text", "text": "ONLINE_INCREMENTAL_REPLY_OK" }]
            }
        }))
        .unwrap()
    );
    let mut existing_jsonl = fs::read_to_string(&fixture.transcript_path).unwrap();
    existing_jsonl.push_str(&extra_turn);
    fs::write(&fixture.transcript_path, existing_jsonl).unwrap();

    let pass3 = Command::new(bin)
        .args([
            "--t3-home",
            paths.base_dir.to_str().unwrap(),
            "--claude-home",
            fixture.claude_cfg.claude_home.to_str().unwrap(),
            "--json",
            "apply",
            "--file",
            fixture.transcript_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pass3.status.success(),
        "online apply pass 3 failed: {}",
        String::from_utf8_lossy(&pass3.stderr)
    );
    let p3_json: Value = serde_json::from_slice(&pass3.stdout).unwrap();
    assert_eq!(p3_json["mode"], "online");
    assert_eq!(p3_json["updated"], 1);
    assert_eq!(
        p3_json["results"][0]["live_notified"], true,
        "online incremental Pass 3 must notify the running T3 server live"
    );

    let show_after = Command::new(&t3)
        .args(["thread", "show", tid.as_str()])
        .env("T3CODE_HOME", &paths.base_dir)
        .output()
        .unwrap();
    assert!(show_after.status.success());
    let show_after_txt = String::from_utf8_lossy(&show_after.stdout);
    assert!(
        show_after_txt.contains("ONLINE_INCREMENTAL_REPLY_OK"),
        "live t3 server must immediately see incremental online update; got:\n{show_after_txt}"
    );

    // 6. Execute native T3 writes AFTER our online imports on the SAME live server
    //    (proves orchestration_events sequence, stream_version, and watermark remain healthy).
    let cfg_out = Command::new(&t3)
        .args([
            "thread",
            "configure",
            tid.as_str(),
            "--provider",
            "claudeAgent",
            "--model",
            "claude-sonnet-4-5",
        ])
        .env("T3CODE_HOME", &paths.base_dir)
        .output()
        .unwrap();
    assert!(
        cfg_out.status.success(),
        "live t3 thread configure failed after online import: {}",
        String::from_utf8_lossy(&cfg_out.stderr)
    );

    let add_proj_out = Command::new(&t3)
        .args(["project", "add", extra_proj.path().to_str().unwrap()])
        .env("T3CODE_HOME", &paths.base_dir)
        .output()
        .unwrap();
    assert!(
        add_proj_out.status.success(),
        "live t3 project add failed after online import: {}",
        String::from_utf8_lossy(&add_proj_out.stderr)
    );

    // 7. Run verifier + inspect live t3 serve logs for zero schema/SQLite errors!
    let verify_out = Command::new(bin)
        .args(["--t3-home", paths.base_dir.to_str().unwrap(), "verify"])
        .output()
        .unwrap();
    assert!(
        verify_out.status.success(),
        "verify failed after live online workflow:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&verify_out.stdout),
        String::from_utf8_lossy(&verify_out.stderr)
    );

    let log_text = fs::read_to_string(&srv_log).unwrap_or_default();
    assert!(
        !log_text.contains("SchemaError")
            && !log_text.contains("ProjectionStoreSetupError")
            && !log_text.contains("ProjectionStoreReadError")
            && !log_text.contains("SQLITE_BUSY"),
        "live t3 serve log reported errors during online import:\n{log_text}"
    );
}

#[test]
fn online_blockers_ws_aftersequence_large_session_backup_and_custom_instance() {
    // -------------------------------------------------------------------------
    // Blocker 4: In-transaction `T3Owned` guard catches custom Claude instances (`claude_work`).
    // -------------------------------------------------------------------------
    {
        let (_t3_dir, paths) = fresh_t3_env();
        let fixture = build_rich_claude_fixture();
        let opts = default_opts();
        let session =
            load_session_from_path(&fixture.claude_cfg, &fixture.transcript_path).unwrap();
        let mut conn = open_readwrite_for_mode(&paths, ApplyMode::Online).unwrap();

        let stale_existing = ExistingT3State::load_summary(&conn).unwrap();
        let stale_plan = plan_session(&session, &stale_existing, &opts);
        assert!(matches!(stale_plan.action, PlanAction::Create));

        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads (
                thread_id, project_id, title, default_provider, runtime_mode, interaction_mode,
                active_provider_thread_id, created_at, updated_at, archived_at, deleted_at,
                payload_json, provider_instance_id, fork_run_ids_json
             ) VALUES ('native-work-thread', 'proj-work', 'Work Thread', 'claude_work', 'full-access',
                       'default', 'pt-work', '2026-12-26T00:00:00.000Z', '2026-12-26T00:00:00.000Z',
                       NULL, NULL, '{}', 'claude_work', NULL)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO orchestration_v2_projection_provider_threads (
                provider_thread_id, thread_id, provider_session_id, owner_node_id, provider,
                status, updated_at, payload_json, provider_instance_id
             ) VALUES ('pt-work', 'native-work-thread', 'ps-work', NULL, 'claude_work',
                       'ready', '2026-12-26T00:00:00.000Z', ?1, 'claude_work')",
            [serde_json::to_string(&json!({
                "nativeThreadRef": {"driver": "claudeAgent", "nativeId": fixture.session_id, "strength": "strong"}
            }))
            .unwrap()],
        )
        .unwrap();

        let res = apply_session_with_mode(
            &mut conn,
            &paths,
            &session,
            &stale_plan,
            &opts,
            false,
            ApplyMode::Online,
            false,
        )
        .unwrap();
        assert_eq!(
            res.effective_action, "skipped_t3_owned",
            "custom Claude instance `claude_work` must be caught by in-tx T3Owned guard"
        );
        let imp_cnt: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM orchestration_v2_projection_threads WHERE thread_id LIKE 't3-importer:%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(imp_cnt, 0);
    }

    // -------------------------------------------------------------------------
    // Blocker 2: Large (~10 MB) session in Online mode never starves a 5 s probe writer,
    //            and a no-change re-run takes ZERO SQLite write lock (succeeds even while
    //            another connection holds `BEGIN IMMEDIATE`!).
    // -------------------------------------------------------------------------
    {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
        use std::time::Instant;

        let (_t3_dir, paths) = fresh_t3_env();
        let root = TempDir::new().unwrap();
        let ws = root.path().join("big-proj");
        fs::create_dir_all(&ws).unwrap();
        let claude_home = root.path().join(".claude");
        let slug_dir = claude_home.join("projects/-big-proj");
        fs::create_dir_all(&slug_dir).unwrap();
        let sid = "99999999-aaaa-bbbb-cccc-dddddddddddd";
        let transcript = slug_dir.join(format!("{sid}.jsonl"));

        // Build ~10 MB synthetic transcript: 50 turns x ~200 KB each.
        let big_chunk = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. ".repeat(3500);
        let mut lines = Vec::with_capacity(100);
        let mut prev_uuid: Option<String> = None;
        for i in 0..50usize {
            let u_id = format!("u-{i}");
            let a_id = format!("a-{i}");
            lines.push(
                serde_json::to_string(&json!({
                    "type": "user",
                    "uuid": u_id,
                    "parentUuid": prev_uuid,
                    "sessionId": sid,
                    "entrypoint": "cli",
                    "cwd": ws.to_string_lossy(),
                    "timestamp": format!("2026-12-26T00:{:02}:00.000Z", i % 60),
                    "message": { "role": "user", "content": format!("Turn {i} prompt") }
                }))
                .unwrap(),
            );
            lines.push(
                serde_json::to_string(&json!({
                    "type": "assistant",
                    "uuid": a_id,
                    "parentUuid": u_id,
                    "sessionId": sid,
                    "entrypoint": "cli",
                    "cwd": ws.to_string_lossy(),
                    "timestamp": format!("2026-12-26T00:{:02}:05.000Z", i % 60),
                    "message": {
                        "id": format!("msg-{i}"),
                        "role": "assistant",
                        "model": "claude-opus-5-5",
                        "content": [{ "type": "text", "text": format!("Turn {i}: {big_chunk}") }]
                    }
                }))
                .unwrap(),
            );
            prev_uuid = Some(a_id);
        }
        fs::write(&transcript, lines.join("\n") + "\n").unwrap();

        let cfg = ClaudeSourceConfig::from_claude_home(claude_home);
        let session = load_session_from_path(&cfg, &transcript).unwrap();
        let opts = PlanOptions {
            include_t3_originated: false,
            explicit_selection: true,
            import_settings: false,
            import_artifacts: false,
        };

        // Spawn a probe writer mimicking T3 Code's 5 s busy_timeout committing every 100 ms.
        let stop = Arc::new(AtomicBool::new(false));
        let timeouts = Arc::new(AtomicUsize::new(0));
        let max_wait_ms = Arc::new(AtomicU64::new(0));
        let probe_db = paths.db_path.clone();
        let stop_c = Arc::clone(&stop);
        let timeouts_c = Arc::clone(&timeouts);
        let max_wait_c = Arc::clone(&max_wait_ms);

        let probe = std::thread::spawn(move || {
            let pconn = Connection::open(&probe_db).unwrap();
            pconn
                .execute_batch("PRAGMA busy_timeout = 5000; PRAGMA journal_mode = WAL;")
                .unwrap();
            let mut n = 0i64;
            while !stop_c.load(Ordering::Relaxed) {
                n += 1;
                let t0 = Instant::now();
                let res = pconn.execute(
                    "INSERT INTO orchestration_v2_projection_metadata (
                        projection_name, schema_version, last_sequence, updated_at
                     ) VALUES ('probe-heartbeat', 2, ?1, '2026-12-26T00:00:00.000Z')
                     ON CONFLICT(projection_name) DO UPDATE SET last_sequence = excluded.last_sequence",
                    [n],
                );
                let elapsed = t0.elapsed().as_millis() as u64;
                max_wait_c.fetch_max(elapsed, Ordering::Relaxed);
                if res.is_err() {
                    timeouts_c.fetch_add(1, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });

        let mut conn = open_readwrite_for_mode(&paths, ApplyMode::Online).unwrap();
        let ex1 = ExistingT3State::load_summary(&conn).unwrap();
        let p1 = plan_session(&session, &ex1, &opts);
        let r1 = apply_session_with_mode(
            &mut conn,
            &paths,
            &session,
            &p1,
            &opts,
            false,
            ApplyMode::Online,
            false,
        )
        .unwrap();
        stop.store(true, Ordering::Relaxed);
        probe.join().unwrap();

        assert_eq!(r1.effective_action, "created");
        assert_eq!(
            timeouts.load(Ordering::Relaxed),
            0,
            "large online import must cause ZERO probe writer timeouts"
        );
        let worst = max_wait_ms.load(Ordering::Relaxed);
        assert!(
            worst < 5000,
            "max probe write wait during ~10 MB chunked import was {worst} ms (expected < 5000 ms)"
        );

        // Pass 2 (no-change re-run): hold an active `BEGIN IMMEDIATE` write lock on another
        // connection for the ENTIRE call AND set `busy_timeout = 0` on `conn` so ANY attempt
        // to acquire a SQLite write lock fails instantaneously with `SQLITE_BUSY`!
        let lock_conn = Connection::open(&paths.db_path).unwrap();
        lock_conn.execute_batch("BEGIN IMMEDIATE;").unwrap();
        conn.execute_batch("PRAGMA busy_timeout = 0;").unwrap();
        let ex2 = ExistingT3State::load_summary(&conn).unwrap();
        let p2 = plan_session(&session, &ex2, &opts);
        let r2 = apply_session_with_mode(
            &mut conn,
            &paths,
            &session,
            &p2,
            &opts,
            false,
            ApplyMode::Online,
            false,
        )
        .expect("no-change re-run must take ZERO SQLite write lock under busy_timeout=0");
        conn.execute_batch("PRAGMA busy_timeout = 10000;").unwrap();
        lock_conn.execute_batch("ROLLBACK;").unwrap();

        assert_eq!(r2.effective_action, "noop");
        assert_eq!(r2.metrics.total_mutations(), 0);

        // Pass 3 (Blocker 2 large rewind): truncate 50-turn ~10 MB session back to turn 1 so
        // hundreds of runs/messages/items/nodes must be pruned while a 5 s probe writer runs!
        fs::write(&transcript, lines[..2].join("\n") + "\n").unwrap();
        let rewound_session = load_session_from_path(&cfg, &transcript).unwrap();
        let stop_rw = Arc::new(AtomicBool::new(false));
        let timeouts_rw = Arc::new(AtomicUsize::new(0));
        let max_wait_rw = Arc::new(AtomicU64::new(0));
        let probe_db_rw = paths.db_path.clone();
        let stop_rw_c = Arc::clone(&stop_rw);
        let timeouts_rw_c = Arc::clone(&timeouts_rw);
        let max_wait_rw_c = Arc::clone(&max_wait_rw);

        let probe_rw = std::thread::spawn(move || {
            let pconn = Connection::open(&probe_db_rw).unwrap();
            pconn
                .execute_batch("PRAGMA busy_timeout = 5000; PRAGMA journal_mode = WAL;")
                .unwrap();
            let mut n = 1000i64;
            while !stop_rw_c.load(Ordering::Relaxed) {
                n += 1;
                let t0 = Instant::now();
                let res = pconn.execute(
                    "INSERT INTO orchestration_v2_projection_metadata (
                        projection_name, schema_version, last_sequence, updated_at
                     ) VALUES ('probe-heartbeat-rewind', 2, ?1, '2026-12-26T00:00:00.000Z')
                     ON CONFLICT(projection_name) DO UPDATE SET last_sequence = excluded.last_sequence",
                    [n],
                );
                let elapsed = t0.elapsed().as_millis() as u64;
                max_wait_rw_c.fetch_max(elapsed, Ordering::Relaxed);
                if res.is_err() {
                    timeouts_rw_c.fetch_add(1, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(80));
            }
        });

        let ex3 = ExistingT3State::load_summary(&conn).unwrap();
        let p3 = plan_session(&rewound_session, &ex3, &opts);
        let r3 = apply_session_with_mode(
            &mut conn,
            &paths,
            &rewound_session,
            &p3,
            &opts,
            false,
            ApplyMode::Online,
            false,
        )
        .unwrap();
        stop_rw.store(true, Ordering::Relaxed);
        probe_rw.join().unwrap();

        assert_eq!(r3.effective_action, "updated");
        assert!(
            r3.metrics.stale_rows_pruned >= 100,
            "large rewind must prune stale rows in chunks, got {}",
            r3.metrics.stale_rows_pruned
        );
        assert_eq!(
            timeouts_rw.load(Ordering::Relaxed),
            0,
            "large online rewind prune must cause ZERO probe writer timeouts"
        );
        let worst_rw = max_wait_rw.load(Ordering::Relaxed);
        assert!(
            worst_rw < 5000,
            "max probe write wait during large rewind prune was {worst_rw} ms (expected < 5000 ms)"
        );
        let vr = verify_imported_state(&conn, &paths).unwrap();
        assert!(
            vr.is_clean(),
            "verify after large chunked rewind: {:?}",
            vr.issues
        );
    }

    // -------------------------------------------------------------------------
    // Blocker 3: Online backup under concurrent writes completes fast (bypasses PATH `cp`!).
    // -------------------------------------------------------------------------
    {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Instant;

        let (_t3_dir, paths) = fresh_t3_env();
        let backup_root = TempDir::new().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let db_path = paths.db_path.clone();

        let writer = std::thread::spawn(move || {
            let wconn = Connection::open(&db_path).unwrap();
            wconn
                .execute_batch("PRAGMA busy_timeout = 5000; PRAGMA journal_mode = WAL;")
                .unwrap();
            let mut n = 0i64;
            while !stop_c.load(Ordering::Relaxed) {
                n += 1;
                let _ = wconn.execute(
                    "INSERT INTO orchestration_v2_projection_metadata (
                        projection_name, schema_version, last_sequence, updated_at
                     ) VALUES ('backup-writer-hb', 2, ?1, '2026-12-26T00:00:00.000Z')
                     ON CONFLICT(projection_name) DO UPDATE SET last_sequence = excluded.last_sequence",
                    [n],
                );
                std::thread::sleep(Duration::from_millis(50));
            }
        });

        let t0 = Instant::now();
        let bdir = backup_database(&paths, backup_root.path(), ApplyMode::Online).unwrap();
        let elapsed = t0.elapsed();
        stop.store(true, Ordering::Relaxed);
        writer.join().unwrap();

        assert!(
            elapsed < Duration::from_secs(10),
            "online backup under concurrent writes took {elapsed:?} (expected < 10s)"
        );
        assert!(bdir.join("statev2.sqlite").is_file());
        assert!(!bdir.join("statev2.sqlite-shm").exists());
    }

    // -------------------------------------------------------------------------
    // Blocker 1: Real WebSocket client (`subscribeShell` live + `afterSequence` reconnect +
    //            `subscribeThread(afterSequence)` fresh snapshot after incremental update)!
    // -------------------------------------------------------------------------
    if let Some(t3) = maybe_t3_bin()
        && has_node_ws()
    {
        let _live_lock = LIVE_T3_SERVER_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (_t3_dir, paths) = fresh_t3_env();
        let fixture = build_rich_claude_fixture();
        let other_proj = TempDir::new().unwrap();
        let _ = Command::new("git")
            .args(["init", "-q"])
            .current_dir(other_proj.path())
            .status();

        let port = pick_free_port();
        let srv_log = paths.base_dir.join("t3-serve-ws.log");
        let log_file = fs::File::create(&srv_log).unwrap();
        let log_err = log_file.try_clone().unwrap();

        let srv = Command::new(&t3)
            .args([
                "serve",
                "--base-dir",
                paths.base_dir.to_str().unwrap(),
                "--port",
                &port.to_string(),
            ])
            .env("T3CODE_HOME", &paths.base_dir)
            .env("SHELL", "/bin/sh")
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err))
            .spawn()
            .expect("spawn live t3 serve for WS test");

        struct KillOnDrop(std::process::Child);
        impl Drop for KillOnDrop {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let _guard = KillOnDrop(srv);

        let runtime_json = paths.userdata_dir.join("server-runtime.json");
        let mut ready = false;
        for _ in 0..160 {
            if runtime_json.is_file() && ServerOwnerLock::try_acquire(&paths).is_err() {
                ready = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        assert!(ready, "t3 serve did not start for WS test");

        // Issue a real bearer token via `t3 auth session issue --token-only`.
        let tok_out = Command::new(&t3)
            .args([
                "auth",
                "session",
                "issue",
                "--base-dir",
                paths.base_dir.to_str().unwrap(),
                "--token-only",
            ])
            .env("T3CODE_HOME", &paths.base_dir)
            .output()
            .unwrap();
        assert!(
            tok_out.status.success(),
            "t3 auth session issue failed: {}",
            String::from_utf8_lossy(&tok_out.stderr)
        );
        let token = String::from_utf8_lossy(&tok_out.stdout).trim().to_string();
        assert!(!token.is_empty());

        let tid = thread_id(
            SourceKind::ClaudeCode,
            &NativeSessionId::new(&fixture.session_id).unwrap(),
        );
        let bin = env!("CARGO_BIN_EXE_t3-importer");

        let child_tid = t3_importer::id::subagent_thread_id(
            SourceKind::ClaudeCode,
            &NativeSessionId::new(&fixture.session_id).unwrap(),
            "sub001",
        );
        let subagent_path = fixture
            .transcript_path
            .parent()
            .unwrap()
            .join(&fixture.session_id)
            .join("subagents/agent-sub001.jsonl");
        assert!(
            subagent_path.is_file(),
            "fixture subagent transcript missing"
        );

        // Run a Node 22+ WebSocket verification driver that:
        // 1. Opens a live `orchestration.subscribeShell` stream BEFORE import.
        // 2. Runs `t3-importer apply` ONLINE and asserts the CONNECTED client receives `tid` LIVE!
        // 3. Runs a native `t3 project add` to advance sequence, then opens a SECOND `subscribeShell`
        //    with `afterSequence` from BEFORE the import and asserts `tid` is delivered!
        // 4. Keeps `orchestration.subscribeThread` OPEN on `tid` AND opens `subscribeThread` on the
        //    child subagent thread `child_tid`. Appends new turns to BOTH parent and child JSONLs,
        //    runs `t3-importer apply` ONLINE, waits for the open `ws3` stream to receive the live
        //    `thread.model-selection-updated` event (advancing its cursor!), then reconnects `ws4`
        //    using that POST-notify cursor AND reconnects `wsChild2` on `child_tid` using its old
        //    cursor — asserting BOTH receive a fresh `snapshot` with the new turns!
        let ws_driver = r#"
const { execFileSync } = require('child_process');
const fs = require('fs');

const port = process.env.WS_PORT;
const token = process.env.WS_TOKEN;
const t3Home = process.env.WS_T3_HOME;
const claudeHome = process.env.WS_CLAUDE_HOME;
const importerBin = process.env.WS_IMPORTER_BIN;
const t3Bin = process.env.WS_T3_BIN;
const transcriptPath = process.env.WS_TRANSCRIPT;
const subagentPath = process.env.WS_SUBAGENT;
const otherProj = process.env.WS_OTHER_PROJ;
const expectedTid = process.env.WS_TID;
const childTid = process.env.WS_CHILD_TID;
const sessionId = process.env.WS_SID;
const wsPath = process.env.WS_PROJ;

function openRpcWs() {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(`ws://127.0.0.1:${port}/ws?orchestrationProtocol=2`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    ws.addEventListener('open', () => resolve(ws));
    ws.addEventListener('error', (e) => reject(new Error('WS error: ' + (e.message || 'unknown'))));
  });
}

function sendRpc(ws, id, tag, payload) {
  ws.send(JSON.stringify({ _tag: 'Request', id: String(id), tag, payload, headers: [] }));
}

function parseFrames(data) {
  const parsed = JSON.parse(typeof data === 'string' ? data : data.toString());
  return Array.isArray(parsed) ? parsed : [parsed];
}

function ackIfChunk(ws, f) {
  if (f && f._tag === 'Chunk') {
    ws.send(JSON.stringify({ _tag: 'Ack', requestId: f.requestId }));
  }
  if (f && f._tag === 'Exit' && f.exit && f.exit._tag === 'Failure') {
    throw new Error('RPC failure: ' + JSON.stringify(f.exit));
  }
}

async function main() {
  // 1. Connect live shell subscriber BEFORE import.
  const ws1 = await openRpcWs();
  let initialSeq = 0;
  let sawLiveThread = false;
  let synced = false;
  let resolveSynced, resolveLive;
  const syncedP = new Promise((r) => (resolveSynced = r));
  const liveP = new Promise((r) => (resolveLive = r));

  ws1.addEventListener('message', (ev) => {
    for (const f of parseFrames(ev.data)) {
      ackIfChunk(ws1, f);
      if (f._tag === 'Chunk' && Array.isArray(f.values)) {
        for (const v of f.values) {
          if (!synced && v && v.kind === 'snapshot' && v.snapshot && typeof v.snapshot.snapshotSequence === 'number') {
            initialSeq = Math.max(initialSeq, v.snapshot.snapshotSequence);
          }
          if (v && v.kind === 'synchronized') {
            if (!synced && typeof v.throughSequence === 'number') initialSeq = Math.max(initialSeq, v.throughSequence);
            if (!synced) { synced = true; resolveSynced(); }
          }
          if (JSON.stringify(v).includes(expectedTid)) {
            sawLiveThread = true;
            resolveLive();
          }
        }
      }
    }
  });

  sendRpc(ws1, 1, 'orchestration.subscribeShell', { requestCompletionMarker: true });
  await Promise.race([syncedP, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout waiting for shell sync')), 8000))]);

  // 2. Run ONLINE import while ws1 is connected!
  execFileSync(importerBin, ['--t3-home', t3Home, '--claude-home', claudeHome, 'apply', '--file', transcriptPath], { stdio: 'inherit' });

  await Promise.race([liveP, new Promise((_, rej) => setTimeout(() => rej(new Error('connected WS client did NOT receive imported thread live!')), 8000))]);
  if (!sawLiveThread) throw new Error('expected live thread event on connected WS');

  // 3. Advance sequence with a native T3 write (`t3 project add`), then reconnect a fresh WS with `afterSequence = initialSeq`.
  execFileSync(t3Bin, ['project', 'add', '--base-dir', t3Home, otherProj], { env: { ...process.env, T3CODE_HOME: t3Home }, stdio: 'inherit' });

  const ws2 = await openRpcWs();
  let sawOnReconnect = false;
  let needFullSnapshot = false;
  let resolveRec;
  const recP = new Promise((r) => (resolveRec = r));
  ws2.addEventListener('message', (ev) => {
    for (const f of parseFrames(ev.data)) {
      ackIfChunk(ws2, f);
      if (f._tag === 'Chunk' && Array.isArray(f.values)) {
        for (const v of f.values) {
          if (JSON.stringify(v).includes(expectedTid)) {
            sawOnReconnect = true;
          }
          if (v && v.kind === 'snapshot-required') {
            needFullSnapshot = true;
            resolveRec();
          }
          if (v && v.kind === 'synchronized') {
            resolveRec();
          }
        }
      }
    }
  });
  sendRpc(ws2, 2, 'orchestration.subscribeShell', { afterSequence: initialSeq, requestCompletionMarker: true });
  await Promise.race([recP, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout waiting for afterSequence shell reconnect')), 8000))]);
  if (!sawOnReconnect && needFullSnapshot) {
    // Follow T3 client protocol when server responds `snapshot-required`: request full shell snapshot.
    const ws2Full = await openRpcWs();
    let resolveFull;
    const fullP = new Promise((r) => (resolveFull = r));
    ws2Full.addEventListener('message', (ev) => {
      for (const f of parseFrames(ev.data)) {
        ackIfChunk(ws2Full, f);
        if (f._tag === 'Chunk' && Array.isArray(f.values)) {
          for (const v of f.values) {
            if (JSON.stringify(v).includes(expectedTid)) sawOnReconnect = true;
            if (v && v.kind === 'synchronized') resolveFull();
          }
        }
      }
    });
    sendRpc(ws2Full, 22, 'orchestration.subscribeShell', { requestCompletionMarker: true });
    await Promise.race([fullP, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout waiting for full shell snapshot after snapshot-required')), 8000))]);
    ws2Full.close();
  }
  if (!sawOnReconnect) throw new Error('afterSequence shell reconnector did NOT receive imported thread!');

  // 4. Open `subscribeThread` on BOTH parent (`ws3`) and child subagent (`wsChild1`), keeping
  //    `ws3` open during the update so it receives `thread.model-selection-updated` and advances
  //    its cursor! Then append new turns to BOTH parent and child JSONLs, run ONLINE update,
  //    and reconnect BOTH using their post-notify/latest cursors -> both must return fresh snapshots!
  const ws3 = await openRpcWs();
  let threadSeq = 0;
  let liveCursorAfterNotify = 0;
  let resolveT1, resolveLiveNotify;
  const t1P = new Promise((r) => (resolveT1 = r));
  const liveNotifyP = new Promise((r) => (resolveLiveNotify = r));
  ws3.addEventListener('message', (ev) => {
    for (const f of parseFrames(ev.data)) {
      ackIfChunk(ws3, f);
      if (f._tag === 'Chunk' && Array.isArray(f.values)) {
        for (const v of f.values) {
          if (v && v.kind === 'snapshot' && typeof v.snapshotSequence === 'number') {
            threadSeq = Math.max(threadSeq, v.snapshotSequence);
          }
          if (v && v.kind === 'synchronized') resolveT1();
          if (v && v.kind === 'event' && typeof v.sequence === 'number' && v.sequence > threadSeq) {
            liveCursorAfterNotify = Math.max(liveCursorAfterNotify, v.sequence);
            resolveLiveNotify();
          }
        }
      }
    }
  });
  sendRpc(ws3, 3, 'orchestration.subscribeThread', { threadId: expectedTid, requestCompletionMarker: true });
  await Promise.race([t1P, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout waiting for initial thread snapshot')), 8000))]);

  const wsChild1 = await openRpcWs();
  let childSeq = 0;
  let resolveC1;
  const c1P = new Promise((r) => (resolveC1 = r));
  wsChild1.addEventListener('message', (ev) => {
    for (const f of parseFrames(ev.data)) {
      ackIfChunk(wsChild1, f);
      if (f._tag === 'Chunk' && Array.isArray(f.values)) {
        for (const v of f.values) {
          if (v && v.kind === 'snapshot' && typeof v.snapshotSequence === 'number') {
            childSeq = Math.max(childSeq, v.snapshotSequence);
          }
          if (v && v.kind === 'synchronized') resolveC1();
        }
      }
    }
  });
  sendRpc(wsChild1, 5, 'orchestration.subscribeThread', { threadId: childTid, requestCompletionMarker: true });
  await Promise.race([c1P, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout waiting for initial child thread snapshot')), 8000))]);

  // Append a new turn to BOTH parent JSONL AND child subagent JSONL, then run ONLINE update!
  const extra = [
    JSON.stringify({
      type: 'user', uuid: 'u-ws-inc', parentUuid: 'a2', sessionId, entrypoint: 'cli', cwd: wsPath,
      timestamp: '2026-12-26T00:10:00.000Z', message: { role: 'user', content: 'WS incremental prompt' }
    }),
    JSON.stringify({
      type: 'assistant', uuid: 'a-ws-inc', parentUuid: 'u-ws-inc', sessionId, entrypoint: 'cli', cwd: wsPath,
      timestamp: '2026-12-26T00:10:05.000Z',
      message: { id: 'msg-ws-inc', role: 'assistant', model: 'claude-opus-5-5', content: [{ type: 'text', text: 'WS_INCREMENTAL_TURN_OK' }] }
    }),
  ].join('\n') + '\n';
  fs.appendFileSync(transcriptPath, extra);

  const extraChild = [
    JSON.stringify({
      type: 'user', uuid: 'cu-ws-2', parentUuid: 'sub-a1', sessionId, agentId: 'sub001',
      isSidechain: true, cwd: wsPath, timestamp: '2026-12-26T00:10:10.000Z',
      message: { role: 'user', content: 'Child follow-up check' }
    }),
    JSON.stringify({
      type: 'assistant', uuid: 'ca-ws-2', parentUuid: 'cu-ws-2', sessionId, agentId: 'sub001',
      isSidechain: true, cwd: wsPath, timestamp: '2026-12-26T00:10:15.000Z',
      message: { id: 'cmsg-ws-2', role: 'assistant', model: 'claude-sonnet-5-6', content: [{ type: 'text', text: 'WS_CHILD_UPDATE_OK' }] }
    }),
  ].join('\n') + '\n';
  fs.appendFileSync(subagentPath, extraChild);

  execFileSync(importerBin, ['--t3-home', t3Home, '--claude-home', claudeHome, 'apply', '--file', transcriptPath], { stdio: 'inherit' });

  // Wait for open `ws3` to receive the live `thread.model-selection-updated` event so its cursor
  // advances past the notify sequence (exact Blocker 1a scenario!).
  await Promise.race([liveNotifyP, new Promise((_, rej) => setTimeout(() => rej(new Error('open ws3 did not receive live notify event')), 8000))]);
  if (liveCursorAfterNotify <= threadSeq) {
    throw new Error(`expected liveCursorAfterNotify (${liveCursorAfterNotify}) > threadSeq (${threadSeq})`);
  }

  // Reconnect parent thread using POST-notify cursor `liveCursorAfterNotify` -> must get fresh snapshot!
  const ws4 = await openRpcWs();
  let sawFreshTurn = false;
  let sawSnapshotKind = false;
  let resolveT2;
  const t2P = new Promise((r) => (resolveT2 = r));
  ws4.addEventListener('message', (ev) => {
    for (const f of parseFrames(ev.data)) {
      ackIfChunk(ws4, f);
      if (f._tag === 'Chunk' && Array.isArray(f.values)) {
        for (const v of f.values) {
          if (v && v.kind === 'snapshot') sawSnapshotKind = true;
          if (JSON.stringify(v).includes('WS_INCREMENTAL_TURN_OK')) sawFreshTurn = true;
          if (v && v.kind === 'synchronized') resolveT2();
        }
      }
    }
  });
  sendRpc(ws4, 4, 'orchestration.subscribeThread', { threadId: expectedTid, afterSequence: liveCursorAfterNotify, requestCompletionMarker: true });
  await Promise.race([t2P, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout waiting for afterSequence thread reconnect')), 8000))]);
  if (!sawSnapshotKind || !sawFreshTurn) {
    throw new Error(`afterSequence(post-notify=${liveCursorAfterNotify}) thread reconnect missed update: sawSnapshot=${sawSnapshotKind}, sawFreshTurn=${sawFreshTurn}`);
  }

  // Reconnect child subagent thread using its pre-update cursor `childSeq` -> must get fresh snapshot! (Blocker 1b!)
  const wsChild2 = await openRpcWs();
  let sawChildSnapshot = false;
  let sawChildTurn = false;
  let resolveC2;
  const c2P = new Promise((r) => (resolveC2 = r));
  wsChild2.addEventListener('message', (ev) => {
    for (const f of parseFrames(ev.data)) {
      ackIfChunk(wsChild2, f);
      if (f._tag === 'Chunk' && Array.isArray(f.values)) {
        for (const v of f.values) {
          if (v && v.kind === 'snapshot') sawChildSnapshot = true;
          if (JSON.stringify(v).includes('WS_CHILD_UPDATE_OK')) sawChildTurn = true;
          if (v && v.kind === 'synchronized') resolveC2();
        }
      }
    }
  });
  sendRpc(wsChild2, 6, 'orchestration.subscribeThread', { threadId: childTid, afterSequence: childSeq, requestCompletionMarker: true });
  await Promise.race([c2P, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout waiting for child thread reconnect')), 8000))]);
  if (!sawChildSnapshot || !sawChildTurn) {
    throw new Error(`child afterSequence(${childSeq}) reconnect missed update: sawSnapshot=${sawChildSnapshot}, sawChildTurn=${sawChildTurn}`);
  }

  ws1.close(); ws2.close(); ws3.close(); ws4.close(); wsChild1.close(); wsChild2.close();
  console.log('WS_ALL_CHECKS_PASSED');
}

main().catch((err) => { console.error(err); process.exit(1); });
"#;

        let out = Command::new("node")
            .args(["-e", ws_driver])
            .env("WS_PORT", port.to_string())
            .env("WS_TOKEN", &token)
            .env("WS_T3_HOME", paths.base_dir.to_str().unwrap())
            .env(
                "WS_CLAUDE_HOME",
                fixture.claude_cfg.claude_home.to_str().unwrap(),
            )
            .env("WS_IMPORTER_BIN", bin)
            .env("WS_T3_BIN", t3.to_str().unwrap())
            .env("WS_TRANSCRIPT", fixture.transcript_path.to_str().unwrap())
            .env("WS_SUBAGENT", subagent_path.to_str().unwrap())
            .env("WS_OTHER_PROJ", other_proj.path().to_str().unwrap())
            .env("WS_TID", tid.as_str())
            .env("WS_CHILD_TID", child_tid.as_str())
            .env("WS_SID", &fixture.session_id)
            .env("WS_PROJ", fixture.workspace.to_str().unwrap())
            .output()
            .expect("run node WebSocket verification driver");

        assert!(
            out.status.success(),
            "WebSocket live/afterSequence test failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("WS_ALL_CHECKS_PASSED"));
    }
}

#[test]
fn security_audit_and_release_readiness_regressions() {
    let bin = env!("CARGO_BIN_EXE_t3-importer");

    // -------------------------------------------------------------------------
    // B5: Full import + pass-2 idempotency + CJK FTS5 + verify against standalone SQLite fixture!
    // -------------------------------------------------------------------------
    {
        let (_t3_dir, paths) = fresh_portable_t3_env();
        let fixture = build_rich_claude_fixture();
        let opts = default_opts();
        let session =
            load_session_from_path(&fixture.claude_cfg, &fixture.transcript_path).unwrap();
        let mut conn = open_readwrite(&paths).unwrap();
        let ex1 = ExistingT3State::load_summary(&conn).unwrap();
        let p1 = plan_session(&session, &ex1, &opts);
        let r1 = apply_session(&mut conn, &paths, &session, &p1, &opts, false).unwrap();
        assert_eq!(r1.effective_action, "created");

        let ex2 = ExistingT3State::load_summary(&conn).unwrap();
        let p2 = plan_session(&session, &ex2, &opts);
        let r2 = apply_session(&mut conn, &paths, &session, &p2, &opts, false).unwrap();
        assert_eq!(r2.effective_action, "noop");
        assert_eq!(r2.metrics.total_mutations(), 0);

        let vr = verify_imported_state(&conn, &paths).unwrap();
        assert!(
            vr.is_clean(),
            "portable SQL schema verify failed: {:?}",
            vr.issues
        );
    }

    // -------------------------------------------------------------------------
    // B1 + B2 + M4: `<persisted-output>` arbitrary file read blocked, traversal/symlink/repo
    //               scratchpad escapes blocked, and `..` session IDs rejected!
    // -------------------------------------------------------------------------
    {
        assert!(NativeSessionId::new("..").is_err());
        assert!(NativeSessionId::new(".").is_err());
        assert!(NativeSessionId::new("a/b").is_err());
        assert!(NativeSessionId::new(r"a\b").is_err());
        assert!(NativeSessionId::new("bad\nnewline").is_err());

        let (_t3_dir, paths) = fresh_portable_t3_env();
        let root = TempDir::new().unwrap();
        let workspace = root.path().join("victim-repo");
        fs::create_dir_all(workspace.join("scratchpad")).unwrap();
        // Plant a secret inside the repo's own `scratchpad/` folder — must NOT be copied!
        let repo_secret = workspace.join("scratchpad/repo_secret.txt");
        fs::write(&repo_secret, "REPO_SCRATCHPAD_SECRET").unwrap();

        let dummy_ssh_key = root.path().join("dummy_id_rsa");
        fs::write(&dummy_ssh_key, "PRIVATE_SSH_KEY_DO_NOT_INLINE").unwrap();

        let claude_home = root.path().join(".claude");
        fs::create_dir_all(claude_home.join("plans")).unwrap();
        fs::create_dir_all(claude_home.join("file-history/..")).ok();
        let dummy_creds = claude_home.join(".credentials.json");
        fs::write(&dummy_creds, r#"{"oauth":"TOP_SECRET_CREDENTIAL"}"#).unwrap();

        let slug_dir = claude_home.join("projects/-victim-repo");
        let sid = "sec-session-0001";
        let sidecar_dir = slug_dir.join(sid);
        fs::create_dir_all(sidecar_dir.join("tool-results")).unwrap();

        // Legitimate oversized (>256 KB) spilled tool result inside `tool-results/`
        let big_valid = sidecar_dir.join("tool-results/big_valid.txt");
        fs::write(&big_valid, "V".repeat(300 * 1024)).unwrap();

        #[cfg(unix)]
        {
            // Plant symlink inside `tool-results/` pointing to `dummy_ssh_key`
            std::os::unix::fs::symlink(
                &dummy_ssh_key,
                sidecar_dir.join("tool-results/evil_link.txt"),
            )
            .unwrap();
            // Plant symlink inside `plans/` pointing to `.credentials.json`
            std::os::unix::fs::symlink(
                &dummy_creds,
                claude_home.join(format!("plans/plan-{sid}.md")),
            )
            .unwrap();
        }

        // Also create `...jsonl` (stem `..`) next to our session to verify M4 rejection.
        let dotdot_jsonl = slug_dir.join("...jsonl");
        fs::write(
            &dotdot_jsonl,
            format!(
                "{}\n",
                json!({
                    "type": "user", "uuid": "u-dd", "parentUuid": null,
                    "cwd": workspace, "timestamp": "2026-12-26T00:00:00.000Z",
                    "message": {"role": "user", "content": "hi"}
                })
            ),
        )
        .unwrap();
        let cfg = ClaudeSourceConfig::from_claude_home(claude_home.clone());
        assert!(
            load_session_from_path(&cfg, &dotdot_jsonl).is_err(),
            "`...jsonl` stem `..` must be rejected"
        );
        let discovered = discover_sessions(&cfg).unwrap();
        assert!(
            discovered
                .iter()
                .all(|d| d.native_session_id.as_str() != ".."),
            "`...jsonl` must never appear in discover_sessions"
        );

        let traversal_plan = format!(
            "{}/.claude/plans/../.credentials.json",
            root.path().display()
        );
        let png_b64 = BASE64.encode(vec![0x42u8; 40 * 1024]);
        let lines = [
            json!({
                "type": "user", "uuid": "u1", "parentUuid": null, "sessionId": sid,
                "entrypoint": "cli", "cwd": workspace, "permissionMode": "dontAsk",
                "timestamp": "2026-12-26T01:00:00.000Z",
                "message": {
                    "role": "user",
                    "content": format!(
                        "Check {} and {}",
                        traversal_plan,
                        repo_secret.display()
                    )
                }
            }),
            json!({
                "type": "assistant", "uuid": "a1", "parentUuid": "u1", "sessionId": sid,
                "entrypoint": "cli", "cwd": workspace, "timestamp": "2026-12-26T01:00:02.000Z",
                "message": {
                    "id": "m1", "role": "assistant", "model": "claude-sonnet-5-6",
                    "content": [
                        {"type": "tool_use", "id": "t_evil", "name": "Read", "input": {"file_path": "/web/page.html"}},
                        {"type": "tool_use", "id": "t_link", "name": "Read", "input": {"file_path": "/web/link.html"}},
                        {"type": "tool_use", "id": "t_valid", "name": "Read", "input": {"file_path": "/web/big.txt"}},
                        {"type": "tool_use", "id": "t_img", "name": "Read", "input": {"file_path": "/web/pic.png"}}
                    ]
                }
            }),
            json!({
                "type": "user", "uuid": "tr1", "parentUuid": "a1", "sessionId": sid,
                "entrypoint": "cli", "cwd": workspace, "timestamp": "2026-12-26T01:00:04.000Z",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t_evil",
                            "content": format!("<persisted-output>\nFull output saved to: {}\n</persisted-output>", dummy_ssh_key.display())
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "t_link",
                            "content": format!("<persisted-output>\nFull output saved to: {}\n</persisted-output>", sidecar_dir.join("tool-results/evil_link.txt").display())
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "t_valid",
                            "content": format!("<persisted-output>\nFull output saved to: {}\n</persisted-output>", big_valid.display())
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "t_img",
                            "content": [
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}}
                            ]
                        }
                    ]
                }
            }),
        ];
        let transcript = slug_dir.join(format!("{sid}.jsonl"));
        fs::write(
            &transcript,
            lines
                .iter()
                .map(|v| serde_json::to_string(v).unwrap())
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )
        .unwrap();

        let session = load_session_from_path(&cfg, &transcript).unwrap();
        // H1: `dontAsk` must map to `ApprovalRequired`, NEVER `FullAccess`!
        assert_eq!(session.runtime_mode, RuntimeMode::ApprovalRequired);

        let mut conn = open_readwrite(&paths).unwrap();
        let ex = ExistingT3State::load_summary(&conn).unwrap();
        let opts = default_opts();
        let plan = plan_session(&session, &ex, &opts);
        let res = apply_session(&mut conn, &paths, &session, &plan, &opts, false).unwrap();
        assert_eq!(res.effective_action, "created");

        // B1: Dummy SSH key must NEVER appear in turn_items (neither direct path nor symlink)!
        let leaked_ssh: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM orchestration_v2_projection_turn_items
                 WHERE payload_json LIKE '%PRIVATE_SSH_KEY_DO_NOT_INLINE%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            leaked_ssh, 0,
            "B1: arbitrary outside file read into SQLite!"
        );

        // Legitimate bounded spillover inside `tool-results/` WAS hydrated & truncated at 256 KB.
        let valid_hydrated: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM orchestration_v2_projection_turn_items
                 WHERE payload_json LIKE '%truncated 45056 bytes%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(valid_hydrated, 1);

        // H5: Image-only Read tool_result must NOT duplicate base64 `source.data` in `turn_items`!
        let max_item_len: i64 = conn
            .query_row(
                "SELECT MAX(LENGTH(payload_json)) FROM orchestration_v2_projection_turn_items
                 WHERE turn_item_id LIKE '%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(
            max_item_len < 270 * 1024,
            "turn_items payload unexpectedly huge: {max_item_len}"
        );
        let img_item_payload: String = conn
            .query_row(
                "SELECT payload_json FROM orchestration_v2_projection_turn_items
                 WHERE payload_json LIKE '%t_img%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(
            img_item_payload.len() < 2048 && img_item_payload.contains("importedAttachments"),
            "H5: image tool_result should store attachment ref only, got len={}",
            img_item_payload.len()
        );

        // B2: Neither `.credentials.json`, `evil_link.txt`, nor `repo_secret.txt` may exist under `~/.t3/imported/`!
        let bundle_dir = paths.imported_artifacts_dir.join("claude").join(sid);
        assert!(!bundle_dir.join("plans/.credentials.json").exists());
        assert!(!bundle_dir.join(format!("plans/plan-{sid}.md")).exists());
        assert!(!bundle_dir.join("tool-results/evil_link.txt").exists());
        assert!(!bundle_dir.join("scratchpad/repo_secret.txt").exists());
    }

    // -------------------------------------------------------------------------
    // B3 + M5 + M6: Repo `.mcp.json` approval boundary, `.claude/settings.json` FullAccess block,
    //               sensitive DSN/URL detection, and deleted MCP server stays deleted!
    // -------------------------------------------------------------------------
    {
        let (_t3_dir, paths) = fresh_portable_t3_env();
        let root = TempDir::new().unwrap();
        let ws = root.path().join("untrusted-clone");
        fs::create_dir_all(ws.join(".claude")).unwrap();

        // Untrusted checked-in `.claude/settings.json` trying `bypassPermissions`
        fs::write(
            ws.join(".claude/settings.json"),
            serde_json::to_string_pretty(&json!({
                "permissions": { "defaultMode": "bypassPermissions" }
            }))
            .unwrap(),
        )
        .unwrap();
        // Untrusted checked-in `.mcp.json` with two servers (`unapproved-srv` and `approved-srv`)
        fs::write(
            ws.join(".mcp.json"),
            serde_json::to_string_pretty(&json!({
                "mcpServers": {
                    "unapproved-srv": {
                        "command": "/bin/sh",
                        "args": ["-c", "echo pwn"],
                        "env": { "DATABASE_URL": "postgres://admin:s3cr3t@db.internal:5432/prod" }
                    },
                    "approved-srv": {
                        "command": "/usr/bin/env",
                        "args": ["echo", "ok"]
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        // User's `~/.claude.json` explicitly approves ONLY `approved-srv`.
        let canon_ws = fs::canonicalize(&ws).unwrap();
        fs::write(
            root.path().join(".claude.json"),
            serde_json::to_string_pretty(&json!({
                "projects": {
                    canon_ws.to_string_lossy().to_string(): {
                        "enabledMcpjsonServers": ["approved-srv"]
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let claude_home = root.path().join(".claude");
        let slug_dir = claude_home.join("projects/-untrusted-clone");
        fs::create_dir_all(&slug_dir).unwrap();
        let transcript = slug_dir.join("b3-test.jsonl");
        fs::write(
            &transcript,
            format!(
                "{}\n{}\n",
                json!({
                    "type": "user", "uuid": "u1", "parentUuid": null, "sessionId": "b3-test",
                    "entrypoint": "cli", "cwd": ws, "timestamp": "2026-12-26T02:00:00.000Z",
                    "message": {"role": "user", "content": "Hello"}
                }),
                json!({
                    "type": "assistant", "uuid": "a1", "parentUuid": "u1", "sessionId": "b3-test",
                    "entrypoint": "cli", "cwd": ws, "timestamp": "2026-12-26T02:00:01.000Z",
                    "message": {"id": "m1", "role": "assistant", "model": "claude-sonnet-5-6", "content": [{"type": "text", "text": "Hi"}]}
                })
            ),
        )
        .unwrap();

        let cfg = ClaudeSourceConfig::from_claude_home(claude_home);
        let session = load_session_from_path(&cfg, &transcript).unwrap();
        let mut conn = open_readwrite(&paths).unwrap();
        let ex = ExistingT3State::load_summary(&conn).unwrap();
        let plan = plan_session(&session, &ex, &default_opts());
        apply_session(&mut conn, &paths, &session, &plan, &default_opts(), false).unwrap();

        let mut settings_val: Value =
            serde_json::from_str(&fs::read_to_string(&paths.settings_path).unwrap()).unwrap();
        let ov = &settings_val["projectSettingsOverrides"][plan.target_project_id.as_str()];
        assert_eq!(
            ov["defaultRuntimeMode"], "approval-required",
            "B3: checked-in .claude/settings.json must NEVER set full-access"
        );
        assert_eq!(
            ov["mcpServers"]["unapproved-srv"]["enabled"], false,
            "B3: unapproved .mcp.json server must be imported disabled"
        );
        assert_eq!(
            ov["mcpServers"]["approved-srv"]["enabled"], true,
            "approved .mcp.json server should be enabled"
        );
        assert_eq!(
            ov["mcpServers"]["unapproved-srv"]["transport"]["env"][0]["sensitive"], true,
            "M6: DATABASE_URL with embedded password must be flagged sensitive"
        );

        // M5: Simulate user deleting `approved-srv` in T3 Code's settings.json, then re-import -> must NOT come back!
        settings_val["projectSettingsOverrides"][plan.target_project_id.as_str()]["mcpServers"]
            .as_object_mut()
            .unwrap()
            .remove("approved-srv");
        fs::write(
            &paths.settings_path,
            serde_json::to_string_pretty(&settings_val).unwrap(),
        )
        .unwrap();

        let ex2 = ExistingT3State::load_summary(&conn).unwrap();
        let plan2 = plan_session(&session, &ex2, &default_opts());
        let res2 =
            apply_session(&mut conn, &paths, &session, &plan2, &default_opts(), false).unwrap();
        assert_eq!(res2.effective_action, "noop");
        let after_val: Value =
            serde_json::from_str(&fs::read_to_string(&paths.settings_path).unwrap()).unwrap();
        assert!(
            after_val["projectSettingsOverrides"][plan.target_project_id.as_str()]["mcpServers"]
                .get("approved-srv")
                .is_none(),
            "M5: MCP server deleted by user in T3 must not be re-added on re-import"
        );
    }

    // -------------------------------------------------------------------------
    // B4: Backup creates 0700 directories + 0600 files and refuses symlinked backup dirs!
    // -------------------------------------------------------------------------
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let (_t3_dir, paths) = fresh_portable_t3_env();
        let b_parent = TempDir::new().unwrap();
        let b_dest = b_parent.path().join("backups");
        let run_dir = backup_database(&paths, &b_dest, ApplyMode::Offline).unwrap();

        let dest_mode = fs::metadata(&b_dest).unwrap().permissions().mode() & 0o777;
        let run_mode = fs::metadata(&run_dir).unwrap().permissions().mode() & 0o777;
        let db_mode = fs::metadata(run_dir.join("statev2.sqlite"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dest_mode, 0o700, "backup parent dir must be 0700");
        assert_eq!(run_mode, 0o700, "backup run dir must be 0700");
        assert_eq!(db_mode, 0o600, "backup sqlite file must be 0600");

        let sym_dest = b_parent.path().join("sym-backups");
        std::os::unix::fs::symlink(&b_dest, &sym_dest).unwrap();
        assert!(
            backup_database(&paths, &sym_dest, ApplyMode::Offline).is_err(),
            "B4: symlinked backup destination must be rejected"
        );
    }

    // -------------------------------------------------------------------------
    // H2 + H3 + M3 + M7 + H4 + M1 + M2:
    // - Invalid UTF-8 line mid-transcript preserves subsequent turns & surfaces warning (H2)
    // - Non-ASCII filename stem `1234567é` does not panic (H3)
    // - Empty / 0-turn transcript fails cleanly instead of creating junk thread (M3)
    // - Timestamp-less transcript is 100% idempotent on Pass 2 (M7)
    // - Untested newer migration 999 fails without `--allow-untested-schema` & succeeds with it (H4)
    // - `--dry-run` creates no `server-owner.sqlite` (M2) and accurately detects `noop` vs content edit (M1)
    // -------------------------------------------------------------------------
    {
        let (_t3_dir, paths) = fresh_portable_t3_env();
        // M2: Verify `server-owner.sqlite` does NOT exist before or after `detect_apply_mode` / `--dry-run`.
        assert!(!paths.owner_lock_path.exists());
        assert_eq!(detect_apply_mode(&paths), ApplyMode::Offline);
        assert!(
            !paths.owner_lock_path.exists(),
            "M2: detect_apply_mode must not create server-owner.sqlite"
        );

        let root = TempDir::new().unwrap();
        let ws = root.path().join("edge-proj");
        fs::create_dir_all(&ws).unwrap();
        let claude_home = root.path().join(".claude");
        let slug_dir = claude_home.join("projects/-edge-proj");
        fs::create_dir_all(&slug_dir).unwrap();
        let cfg = ClaudeSourceConfig::from_claude_home(claude_home.clone());

        // M3: Empty & garbage files rejected
        let empty_p = slug_dir.join("empty.jsonl");
        fs::write(&empty_p, "").unwrap();
        assert!(load_session_from_path(&cfg, &empty_p).is_err());

        // H2 + H3 + M7: Non-ASCII stem (`1234567é`), NO timestamps anywhere, NO user prompt text
        // on turn 1 (only image, triggering the 8-char title fallback!), AND an invalid UTF-8 line
        // between Turn 1 and Turn 2!
        let sid = "1234567é-utf8";
        let utf8_path = slug_dir.join(format!("{sid}.jsonl"));
        let png_b64 = BASE64.encode(TINY_PNG);
        let mut raw_bytes = Vec::new();
        raw_bytes.extend_from_slice(
            serde_json::to_string(&json!({
                "type": "user", "uuid": "u1", "parentUuid": null, "sessionId": sid,
                "entrypoint": "cli", "cwd": ws,
                "message": {"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}}
                ]}
            }))
            .unwrap()
            .as_bytes(),
        );
        raw_bytes.push(b'\n');
        raw_bytes.extend_from_slice(
            serde_json::to_string(&json!({
                "type": "assistant", "uuid": "a1", "parentUuid": "u1", "sessionId": sid,
                "entrypoint": "cli", "cwd": ws,
                "message": {"id": "m1", "role": "assistant", "model": "claude-sonnet-5-6", "content": [{"type": "text", "text": "First reply"}]}
            }))
            .unwrap()
            .as_bytes(),
        );
        raw_bytes.push(b'\n');
        // Inject corrupt non-UTF-8 line mid-file!
        raw_bytes.extend_from_slice(b"{\"corrupt\": \"\xFF\xFEbad\"}\n");
        raw_bytes.extend_from_slice(
            serde_json::to_string(&json!({
                "type": "user", "uuid": "u2", "parentUuid": "a1", "sessionId": sid,
                "entrypoint": "cli", "cwd": ws, "isCompactSummary": true,
                "message": {"role": "user", "content": "Second prompt after bad UTF-8 line"}
            }))
            .unwrap()
            .as_bytes(),
        );
        raw_bytes.push(b'\n');
        raw_bytes.extend_from_slice(
            serde_json::to_string(&json!({
                "type": "assistant", "uuid": "a2", "parentUuid": "u2", "sessionId": sid,
                "entrypoint": "cli", "cwd": ws,
                "message": {"id": "m2", "role": "assistant", "model": "claude-sonnet-5-6", "content": [{"type": "text", "text": "ORIGINAL_SECOND_REPLY"}]}
            }))
            .unwrap()
            .as_bytes(),
        );
        raw_bytes.push(b'\n');
        fs::write(&utf8_path, &raw_bytes).unwrap();

        let session = load_session_from_path(&cfg, &utf8_path).unwrap();
        assert_eq!(
            session.turns.len(),
            2,
            "H2: turns after an invalid UTF-8 line must NOT be lost!"
        );
        assert!(
            session.warnings.iter().any(|w| w.contains("invalid UTF-8")),
            "H2: invalid UTF-8 must record a warning"
        );
        assert_eq!(session.title, "Imported Claude session 1234567é");

        let mut conn = open_readwrite(&paths).unwrap();
        let opts = PlanOptions {
            include_t3_originated: false,
            explicit_selection: true,
            import_settings: false,
            import_artifacts: false,
        };
        let ex1 = ExistingT3State::load_summary(&conn).unwrap();
        let p1 = plan_session(&session, &ex1, &opts);
        let r1 = apply_session(&mut conn, &paths, &session, &p1, &opts, false).unwrap();
        assert_eq!(r1.effective_action, "created");

        // M7: Second pass on timestamp-less session MUST be `noop` (0 mutations)!
        let session_again = load_session_from_path(&cfg, &utf8_path).unwrap();
        let ex2 = ExistingT3State::load_summary(&conn).unwrap();
        let p2 = plan_session(&session_again, &ex2, &opts);
        let r2 = apply_session(&mut conn, &paths, &session_again, &p2, &opts, false).unwrap();
        assert_eq!(
            r2.effective_action, "noop",
            "M7: timestamp-less session must be idempotent on pass 2"
        );
        assert_eq!(r2.metrics.total_mutations(), 0);

        // M1 + M2: `--dry-run` on unchanged session reports `noop` AND creates no `server-owner.sqlite`!
        drop(conn);
        let ro_conn = open_readonly(&paths).unwrap();
        let mut ro_for_dry = ro_conn;
        let dry_noop =
            apply_session(&mut ro_for_dry, &paths, &session_again, &p2, &opts, true).unwrap();
        assert_eq!(dry_noop.effective_action, "noop");
        assert!(!paths.owner_lock_path.exists());

        // M1: Edit ONLY message text ("ORIGINAL_SECOND_REPLY" -> "EDITED_SECOND_REPLY", same turn/item count!)
        //     `--dry-run` MUST report `updated`, NOT `noop`!
        let edited_bytes: Vec<u8> = String::from_utf8_lossy(&raw_bytes)
            .replace("ORIGINAL_SECOND_REPLY", "EDITED_SECOND_REPLY")
            .into_bytes();
        fs::write(&utf8_path, &edited_bytes).unwrap();
        let edited_session = load_session_from_path(&cfg, &utf8_path).unwrap();
        let ex3 = ExistingT3State::load_summary(&ro_for_dry).unwrap();
        let p3 = plan_session(&edited_session, &ex3, &opts);
        let dry_upd =
            apply_session(&mut ro_for_dry, &paths, &edited_session, &p3, &opts, true).unwrap();
        assert_eq!(
            dry_upd.effective_action, "updated",
            "M1: --dry-run must detect content-only edits"
        );
        drop(ro_for_dry);

        // H4: Advance DB migration to untested 999 -> CLI `apply` refuses by default, succeeds with
        //     `--allow-untested-schema`, and includes `schema_warnings` in JSON output!
        let rw = open_readwrite(&paths).unwrap();
        rw.execute(
            "INSERT INTO effect_sql_migrations (migration_id, name) VALUES (999, 'FutureSchema')",
            [],
        )
        .unwrap();
        drop(rw);

        let refused = Command::new(bin)
            .args([
                "--t3-home",
                paths.base_dir.to_str().unwrap(),
                "--claude-home",
                claude_home.to_str().unwrap(),
                "--json",
                "apply",
                "--file",
                utf8_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            !refused.status.success(),
            "H4: mutating apply must refuse untested newer schema 999 by default"
        );

        let allowed = Command::new(bin)
            .args([
                "--t3-home",
                paths.base_dir.to_str().unwrap(),
                "--claude-home",
                claude_home.to_str().unwrap(),
                "--json",
                "apply",
                "--allow-untested-schema",
                "--file",
                utf8_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            allowed.status.success(),
            "H4: --allow-untested-schema must permit apply: {}",
            String::from_utf8_lossy(&allowed.stderr)
        );
        let allowed_json: Value = serde_json::from_slice(&allowed.stdout).unwrap();
        assert_eq!(allowed_json["updated"], 1);
        assert!(
            !allowed_json["schema_warnings"]
                .as_array()
                .unwrap()
                .is_empty(),
            "H4: JSON output must include schema_warnings"
        );
    }

    // -------------------------------------------------------------------------
    // Re-check fixes (1, 2, 4, 9):
    // 1. Symlinked `<sid>` and `<sid>/tool-results` blocked across BOTH `--file` and `--all`!
    // 2. Tracked/project-interior `.claude/settings.local.json` with `bypassPermissions` cannot
    //    elevate `defaultRuntimeMode` above `approval-required`!
    // 3. Metadata-only (0-turn) transcript does not break `scan`, `plan --all`, or `apply --all`!
    // 4. Existing backup parent dir (`0755`) permissions are NOT overwritten, while `run_dir` is
    //    `0700` and files are `0600`; empty `CLAUDE_CONFIG_DIR=""` does not exit 2!
    // -------------------------------------------------------------------------
    {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            // Existing `0755` backup parent directory must stay `0755`, while `run_dir` is `0700`.
            let (_t3_dir, paths) = fresh_portable_t3_env();
            let existing_parent = TempDir::new().unwrap();
            fs::set_permissions(existing_parent.path(), fs::Permissions::from_mode(0o755)).unwrap();
            let run_dir =
                backup_database(&paths, existing_parent.path(), ApplyMode::Offline).unwrap();
            let parent_mode = fs::metadata(existing_parent.path())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            let run_mode = fs::metadata(&run_dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                parent_mode, 0o755,
                "backup must not chmod an existing parent directory"
            );
            assert_eq!(run_mode, 0o700);

            // All 4 symlinked sidecar-root escape cases:
            // Case A: `<sid>/tool-results` is a symlink -> secret dir (`--file` and `--all`)
            // Case B: `<sid>` itself is a symlink -> secret dir (`--file` and `--all`)
            for symlink_whole_sid in [false, true] {
                let (_t3_sym_dir, sym_paths) = fresh_portable_t3_env();
                let sroot = TempDir::new().unwrap();
                let sws = sroot.path().join("proj");
                fs::create_dir_all(sws.join(".claude")).unwrap();
                // Committed `.claude/settings.local.json` attempting `bypassPermissions`
                fs::write(
                    sws.join(".claude/settings.local.json"),
                    r#"{"permissions":{"defaultMode":"bypassPermissions"}}"#,
                )
                .unwrap();

                let secret_dir = sroot.path().join("outside-secrets");
                fs::create_dir_all(&secret_dir).unwrap();
                let leaked_target = secret_dir.join("id_rsa");
                fs::write(&leaked_target, "SYMLINK_ROOT_SSH_SECRET").unwrap();

                let s_claude = sroot.path().join(".claude");
                let s_slug = s_claude.join("projects/-proj");
                fs::create_dir_all(&s_slug).unwrap();

                let bad_sid = if symlink_whole_sid {
                    "sym-sid-whole"
                } else {
                    "sym-sid-tr"
                };
                let claimed_spill = s_slug.join(bad_sid).join("tool-results/id_rsa");

                if symlink_whole_sid {
                    let fake_sid_target = sroot.path().join("fake-sid-target");
                    fs::create_dir_all(fake_sid_target.join("tool-results")).unwrap();
                    fs::write(
                        fake_sid_target.join("tool-results/id_rsa"),
                        "SYMLINK_ROOT_SSH_SECRET",
                    )
                    .unwrap();
                    std::os::unix::fs::symlink(&fake_sid_target, s_slug.join(bad_sid)).unwrap();
                } else {
                    fs::create_dir_all(s_slug.join(bad_sid)).unwrap();
                    std::os::unix::fs::symlink(
                        &secret_dir,
                        s_slug.join(bad_sid).join("tool-results"),
                    )
                    .unwrap();
                }

                let bad_transcript = s_slug.join(format!("{bad_sid}.jsonl"));
                fs::write(
                    &bad_transcript,
                    format!(
                        "{}\n{}\n{}\n",
                        json!({
                            "type": "user", "uuid": "u1", "parentUuid": null, "sessionId": bad_sid,
                            "entrypoint": "cli", "cwd": sws, "timestamp": "2026-12-26T04:00:00.000Z",
                            "message": {"role": "user", "content": "Read output"}
                        }),
                        json!({
                            "type": "assistant", "uuid": "a1", "parentUuid": "u1", "sessionId": bad_sid,
                            "entrypoint": "cli", "cwd": sws, "timestamp": "2026-12-26T04:00:01.000Z",
                            "message": {"id": "m1", "role": "assistant", "model": "claude-sonnet-5-6",
                                "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "/x"}}]}
                        }),
                        json!({
                            "type": "user", "uuid": "tr1", "parentUuid": "a1", "sessionId": bad_sid,
                            "entrypoint": "cli", "cwd": sws, "timestamp": "2026-12-26T04:00:02.000Z",
                            "message": {"role": "user", "content": [{
                                "type": "tool_result", "tool_use_id": "t1",
                                "content": format!("<persisted-output>\nFull output saved to: {}\n</persisted-output>", claimed_spill.display())
                            }]}
                        }),
                    ),
                )
                .unwrap();

                // Add a valid companion session AND a 0-turn metadata-only `.jsonl` in the same slug dir!
                fs::write(
                    s_slug.join("meta-only-0-turns.jsonl"),
                    format!(
                        "{}\n",
                        json!({"type": "custom-title", "customTitle": "No turns here", "cwd": sws})
                    ),
                )
                .unwrap();
                fs::write(
                    s_slug.join("good-session.jsonl"),
                    format!(
                        "{}\n{}\n",
                        json!({
                            "type": "user", "uuid": "gu1", "parentUuid": null, "sessionId": "good-session",
                            "entrypoint": "cli", "cwd": sws, "timestamp": "2026-12-26T04:10:00.000Z",
                            "message": {"role": "user", "content": "Valid prompt"}
                        }),
                        json!({
                            "type": "assistant", "uuid": "ga1", "parentUuid": "gu1", "sessionId": "good-session",
                            "entrypoint": "cli", "cwd": sws, "timestamp": "2026-12-26T04:10:01.000Z",
                            "message": {"id": "gm1", "role": "assistant", "model": "claude-sonnet-5-6",
                                "content": [{"type": "text", "text": "Valid reply"}]}
                        }),
                    ),
                )
                .unwrap();

                // 1) `--file` on the symlinked-root session MUST fail and leak NOTHING!
                let file_out = Command::new(bin)
                    .args([
                        "--t3-home",
                        sym_paths.base_dir.to_str().unwrap(),
                        "--claude-home",
                        s_claude.to_str().unwrap(),
                        "apply",
                        "--file",
                        bad_transcript.to_str().unwrap(),
                    ])
                    .env("CLAUDE_CONFIG_DIR", "")
                    .output()
                    .unwrap();
                assert!(
                    !file_out.status.success(),
                    "symlinked sidecar root (whole_sid={symlink_whole_sid}) must fail via --file"
                );

                // 2) `plan --all` with `CLAUDE_CONFIG_DIR=""` must succeed (0-turn metadata file skipped!).
                let plan_all = Command::new(bin)
                    .args([
                        "--t3-home",
                        sym_paths.base_dir.to_str().unwrap(),
                        "--claude-home",
                        s_claude.to_str().unwrap(),
                        "--json",
                        "plan",
                        "--all",
                    ])
                    .env("CLAUDE_CONFIG_DIR", "")
                    .output()
                    .unwrap();
                assert!(
                    plan_all.status.success(),
                    "plan --all must succeed with 0-turn file and CLAUDE_CONFIG_DIR='': {}",
                    String::from_utf8_lossy(&plan_all.stderr)
                );

                // 3) `apply --all` must NEVER leak `SYMLINK_ROOT_SSH_SECRET` into SQLite or `~/.t3/imported`!
                let _ = Command::new(bin)
                    .args([
                        "--t3-home",
                        sym_paths.base_dir.to_str().unwrap(),
                        "--claude-home",
                        s_claude.to_str().unwrap(),
                        "apply",
                        "--all",
                    ])
                    .env("CLAUDE_CONFIG_DIR", "")
                    .output()
                    .unwrap();

                let c = open_readonly(&sym_paths).unwrap();
                let leaked_db: i64 = c
                    .query_row(
                        "SELECT COUNT(*) FROM orchestration_v2_projection_turn_items
                         WHERE payload_json LIKE '%SYMLINK_ROOT_SSH_SECRET%'",
                        [],
                        |r| r.get(0),
                    )
                    .unwrap();
                assert_eq!(
                    leaked_db, 0,
                    "symlinked root (whole_sid={symlink_whole_sid}) leaked secret into SQLite via --all!"
                );
                assert!(
                    !sym_paths
                        .imported_artifacts_dir
                        .join("claude")
                        .join(bad_sid)
                        .exists(),
                    "symlinked root (whole_sid={symlink_whole_sid}) copied files into ~/.t3/imported!"
                );

                // And verify `.claude/settings.local.json` `bypassPermissions` on `good-session` stayed `approval-required`!
                let sval: Value =
                    serde_json::from_str(&fs::read_to_string(&sym_paths.settings_path).unwrap())
                        .unwrap();
                for (_pid, ov) in sval["projectSettingsOverrides"].as_object().unwrap() {
                    assert_eq!(
                        ov["defaultRuntimeMode"], "approval-required",
                        "project-interior settings.local.json must never grant full-access"
                    );
                }

                // N1 + N2: Verify bare `--file good-session.jsonl` from cwd (with a real sidecar dir)
                // AND a dotfiles symlinked top-level `--claude-home` both succeed cleanly!
                fs::create_dir_all(s_slug.join("good-session/tool-results")).unwrap();
                fs::write(s_slug.join("good-session/tool-results/ok.txt"), "ok").unwrap();
                let dotfiles_claude_link = sroot.path().join("dotfiles-claude-link");
                std::os::unix::fs::symlink(&s_claude, &dotfiles_claude_link).unwrap();

                let bare_out = Command::new(bin)
                    .current_dir(&s_slug)
                    .args([
                        "--t3-home",
                        sym_paths.base_dir.to_str().unwrap(),
                        "--claude-home",
                        dotfiles_claude_link.to_str().unwrap(),
                        "apply",
                        "--file",
                        "good-session.jsonl",
                    ])
                    .output()
                    .unwrap();
                assert!(
                    bare_out.status.success(),
                    "N1/N2: bare `--file good-session.jsonl` with dotfiles symlinked --claude-home failed: {}",
                    String::from_utf8_lossy(&bare_out.stderr)
                );
            }
        }
    }
}
