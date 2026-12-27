-- Standalone T3 Code v188-compatible SQLite DDL fixture for running `cargo test`
-- on clean machines and CI runners without a local `t3` installation.

CREATE TABLE effect_sql_migrations (
  migration_id INTEGER PRIMARY KEY NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  name VARCHAR(255) NOT NULL
);

INSERT INTO effect_sql_migrations (migration_id, name)
VALUES (188, 'RefreshMultilineInlineCodeSearchText');

CREATE TABLE orchestration_events (
  sequence INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id TEXT NOT NULL UNIQUE,
  aggregate_kind TEXT NOT NULL,
  stream_id TEXT NOT NULL,
  stream_version INTEGER NOT NULL,
  event_type TEXT NOT NULL,
  occurred_at TEXT NOT NULL,
  command_id TEXT,
  causation_event_id TEXT,
  correlation_id TEXT,
  actor_kind TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  metadata_json TEXT NOT NULL,
  application_event_version INTEGER NOT NULL DEFAULT 1
);

CREATE UNIQUE INDEX idx_orch_events_stream_version
  ON orchestration_events(aggregate_kind, stream_id, stream_version);
CREATE INDEX idx_orch_events_stream_sequence
  ON orchestration_events(aggregate_kind, stream_id, sequence);

CREATE TABLE orchestration_v2_projection_metadata (
  projection_name TEXT PRIMARY KEY,
  schema_version INTEGER NOT NULL,
  last_sequence INTEGER NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE projection_projects (
  project_id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  workspace_root TEXT NOT NULL,
  scripts_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  deleted_at TEXT,
  default_model_selection_json TEXT,
  default_thread_env_mode TEXT,
  favicon_path TEXT,
  auto_pull INTEGER NOT NULL DEFAULT 0,
  project_icon_json TEXT,
  pinned_at TEXT,
  archived_at TEXT,
  has_custom_title INTEGER NOT NULL DEFAULT 0,
  tracked_folders_json TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX idx_projection_projects_workspace_root_deleted_at
  ON projection_projects(workspace_root, deleted_at);

CREATE TABLE orchestration_v2_projection_threads (
  thread_id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  title TEXT NOT NULL,
  default_provider TEXT NOT NULL,
  runtime_mode TEXT NOT NULL,
  interaction_mode TEXT NOT NULL,
  active_provider_thread_id TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  archived_at TEXT,
  deleted_at TEXT,
  payload_json TEXT NOT NULL,
  provider_instance_id TEXT,
  fork_run_ids_json TEXT
);

CREATE INDEX orchestration_v2_projection_threads_project_updated_idx
  ON orchestration_v2_projection_threads(project_id, updated_at);
CREATE INDEX orchestration_v2_projection_threads_root_thread_idx
  ON orchestration_v2_projection_threads(
    CASE WHEN json_valid(payload_json) THEN json_extract(payload_json, '$.lineage.rootThreadId') END
  );

CREATE TABLE orchestration_v2_projection_runs (
  run_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  ordinal INTEGER NOT NULL,
  provider TEXT NOT NULL,
  provider_thread_id TEXT,
  status TEXT NOT NULL,
  requested_at TEXT NOT NULL,
  completed_at TEXT,
  payload_json TEXT NOT NULL,
  provider_instance_id TEXT,
  model_anchor INTEGER NOT NULL DEFAULT 0
);

CREATE UNIQUE INDEX orchestration_v2_projection_runs_thread_ordinal_idx
  ON orchestration_v2_projection_runs(thread_id, ordinal);
CREATE INDEX orchestration_v2_projection_runs_thread_status_idx
  ON orchestration_v2_projection_runs(thread_id, status);

CREATE TABLE orchestration_v2_projection_run_attempts (
  attempt_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  run_id TEXT NOT NULL,
  attempt_ordinal INTEGER NOT NULL,
  root_node_id TEXT NOT NULL,
  provider TEXT NOT NULL,
  provider_thread_id TEXT NOT NULL,
  provider_turn_id TEXT,
  status TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  provider_instance_id TEXT
);

CREATE UNIQUE INDEX orchestration_v2_projection_run_attempts_run_ordinal_idx
  ON orchestration_v2_projection_run_attempts(run_id, attempt_ordinal);
CREATE INDEX orchestration_v2_projection_run_attempts_thread_idx
  ON orchestration_v2_projection_run_attempts(thread_id, run_id);

CREATE TABLE orchestration_v2_projection_nodes (
  node_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  run_id TEXT,
  parent_node_id TEXT,
  root_node_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  provider_thread_id TEXT,
  provider_turn_id TEXT,
  runtime_request_id TEXT,
  checkpoint_scope_id TEXT,
  started_at TEXT,
  completed_at TEXT,
  payload_json TEXT NOT NULL
);

CREATE INDEX orchestration_v2_projection_nodes_thread_run_idx
  ON orchestration_v2_projection_nodes(thread_id, run_id);

CREATE TABLE orchestration_v2_projection_provider_sessions (
  provider_session_id TEXT PRIMARY KEY,
  thread_id TEXT,
  provider TEXT NOT NULL,
  status TEXT NOT NULL,
  model TEXT,
  updated_at TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  driver TEXT,
  provider_instance_id TEXT
);

CREATE INDEX orchestration_v2_projection_provider_sessions_thread_idx
  ON orchestration_v2_projection_provider_sessions(thread_id);

CREATE TABLE orchestration_v2_projection_provider_session_bindings (
  provider_session_id TEXT NOT NULL,
  thread_id TEXT NOT NULL,
  PRIMARY KEY (provider_session_id, thread_id)
);

CREATE INDEX orchestration_v2_projection_provider_session_bindings_thread_idx
  ON orchestration_v2_projection_provider_session_bindings(thread_id);

CREATE TABLE orchestration_v2_projection_provider_threads (
  provider_thread_id TEXT PRIMARY KEY,
  thread_id TEXT,
  owner_node_id TEXT,
  provider TEXT NOT NULL,
  provider_session_id TEXT,
  status TEXT NOT NULL,
  first_run_ordinal INTEGER,
  last_run_ordinal INTEGER,
  updated_at TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  driver TEXT,
  provider_instance_id TEXT
);

CREATE INDEX orchestration_v2_projection_provider_threads_thread_idx
  ON orchestration_v2_projection_provider_threads(thread_id);
CREATE INDEX orchestration_v2_projection_provider_threads_owner_idx
  ON orchestration_v2_projection_provider_threads(owner_node_id);

CREATE TABLE orchestration_v2_projection_provider_turns (
  provider_turn_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  provider_thread_id TEXT NOT NULL,
  node_id TEXT NOT NULL,
  run_attempt_id TEXT,
  ordinal INTEGER NOT NULL,
  status TEXT NOT NULL,
  started_at TEXT,
  completed_at TEXT,
  payload_json TEXT NOT NULL
);

CREATE INDEX orchestration_v2_projection_provider_turns_thread_idx
  ON orchestration_v2_projection_provider_turns(thread_id);
CREATE UNIQUE INDEX orchestration_v2_projection_provider_turns_thread_ordinal_idx
  ON orchestration_v2_projection_provider_turns(provider_thread_id, ordinal);

CREATE TABLE orchestration_v2_projection_messages (
  message_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  run_id TEXT,
  node_id TEXT,
  role TEXT NOT NULL,
  streaming INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  search_text TEXT,
  cjk_bigrams TEXT
);

CREATE INDEX orchestration_v2_projection_messages_thread_created_idx
  ON orchestration_v2_projection_messages(thread_id, created_at, message_id);

CREATE TABLE orchestration_v2_projection_plans (
  plan_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  run_id TEXT,
  node_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  payload_json TEXT NOT NULL
);

CREATE INDEX orchestration_v2_projection_plans_thread_idx
  ON orchestration_v2_projection_plans(thread_id);

CREATE TABLE orchestration_v2_projection_turn_items (
  turn_item_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  run_id TEXT,
  node_id TEXT,
  provider_thread_id TEXT,
  provider_turn_id TEXT,
  parent_item_id TEXT,
  ordinal INTEGER NOT NULL,
  type TEXT NOT NULL,
  status TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  inline_work_output INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX orchestration_v2_projection_turn_items_thread_ordinal_idx
  ON orchestration_v2_projection_turn_items(thread_id, ordinal, turn_item_id);
CREATE INDEX orchestration_v2_projection_turn_items_run_ordinal_idx
  ON orchestration_v2_projection_turn_items(run_id, ordinal);

CREATE TABLE orchestration_v2_turn_item_positions (
  thread_id TEXT NOT NULL,
  turn_item_id TEXT NOT NULL,
  ordinal INTEGER NOT NULL,
  PRIMARY KEY (thread_id, turn_item_id),
  UNIQUE (thread_id, ordinal)
);

CREATE TABLE orchestration_v2_projection_subagents (
  subagent_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  run_id TEXT,
  parent_node_id TEXT NOT NULL,
  provider TEXT NOT NULL,
  provider_thread_id TEXT,
  child_thread_id TEXT,
  origin TEXT NOT NULL,
  status TEXT NOT NULL,
  started_at TEXT,
  completed_at TEXT,
  updated_at TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  driver TEXT,
  provider_instance_id TEXT,
  completion_delivery_state TEXT
);

CREATE INDEX orchestration_v2_projection_subagents_thread_idx
  ON orchestration_v2_projection_subagents(thread_id, started_at, subagent_id);
CREATE INDEX orchestration_v2_projection_subagents_child_thread_idx
  ON orchestration_v2_projection_subagents(child_thread_id);

CREATE TABLE orchestration_v2_projection_turn_item_counts (
  thread_id TEXT NOT NULL,
  run_key TEXT NOT NULL,
  item_count INTEGER NOT NULL,
  PRIMARY KEY (thread_id, run_key)
) WITHOUT ROWID;

CREATE TABLE orchestration_v2_projection_thread_item_counts (
  thread_id TEXT PRIMARY KEY,
  item_count INTEGER NOT NULL
) WITHOUT ROWID;

CREATE TRIGGER orchestration_v2_turn_item_counts_insert
  AFTER INSERT ON orchestration_v2_projection_turn_items
  BEGIN
    INSERT INTO orchestration_v2_projection_turn_item_counts (thread_id, run_key, item_count)
    VALUES (new.thread_id, COALESCE(new.run_id, ''), 1)
    ON CONFLICT (thread_id, run_key) DO UPDATE SET item_count = item_count + 1;
  END;

CREATE TRIGGER orchestration_v2_turn_item_counts_update
  AFTER UPDATE OF thread_id, run_id ON orchestration_v2_projection_turn_items
  WHEN old.thread_id IS NOT new.thread_id OR old.run_id IS NOT new.run_id
  BEGIN
    UPDATE orchestration_v2_projection_turn_item_counts SET item_count = item_count - 1
    WHERE thread_id = old.thread_id AND run_key = COALESCE(old.run_id, '');
    DELETE FROM orchestration_v2_projection_turn_item_counts
    WHERE thread_id = old.thread_id AND run_key = COALESCE(old.run_id, '') AND item_count <= 0;
    INSERT INTO orchestration_v2_projection_turn_item_counts (thread_id, run_key, item_count)
    VALUES (new.thread_id, COALESCE(new.run_id, ''), 1)
    ON CONFLICT (thread_id, run_key) DO UPDATE SET item_count = item_count + 1;
  END;

CREATE TRIGGER orchestration_v2_turn_item_counts_delete
  AFTER DELETE ON orchestration_v2_projection_turn_items
  BEGIN
    UPDATE orchestration_v2_projection_turn_item_counts SET item_count = item_count - 1
    WHERE thread_id = old.thread_id AND run_key = COALESCE(old.run_id, '');
    DELETE FROM orchestration_v2_projection_turn_item_counts
    WHERE thread_id = old.thread_id AND run_key = COALESCE(old.run_id, '') AND item_count <= 0;
  END;

CREATE TRIGGER orchestration_v2_thread_item_counts_count_insert
  AFTER INSERT ON orchestration_v2_projection_turn_item_counts
  WHEN new.run_key = ''
    OR EXISTS (SELECT 1 FROM orchestration_v2_projection_runs WHERE run_id = new.run_key)
  BEGIN
    INSERT INTO orchestration_v2_projection_thread_item_counts (thread_id, item_count)
    VALUES (new.thread_id, new.item_count)
    ON CONFLICT (thread_id) DO UPDATE SET item_count = item_count + excluded.item_count;
  END;

CREATE TRIGGER orchestration_v2_thread_item_counts_count_update
  AFTER UPDATE ON orchestration_v2_projection_turn_item_counts
  BEGIN
    UPDATE orchestration_v2_projection_thread_item_counts
    SET item_count = item_count - old.item_count
    WHERE thread_id = old.thread_id
      AND (old.run_key = ''
        OR EXISTS (SELECT 1 FROM orchestration_v2_projection_runs WHERE run_id = old.run_key));
    INSERT INTO orchestration_v2_projection_thread_item_counts (thread_id, item_count)
    SELECT new.thread_id, new.item_count
    WHERE new.run_key = ''
      OR EXISTS (SELECT 1 FROM orchestration_v2_projection_runs WHERE run_id = new.run_key)
    ON CONFLICT (thread_id) DO UPDATE SET item_count = item_count + excluded.item_count;
    DELETE FROM orchestration_v2_projection_thread_item_counts
    WHERE thread_id = old.thread_id AND item_count <= 0;
  END;

CREATE TRIGGER orchestration_v2_thread_item_counts_count_delete
  AFTER DELETE ON orchestration_v2_projection_turn_item_counts
  WHEN old.run_key = ''
    OR EXISTS (SELECT 1 FROM orchestration_v2_projection_runs WHERE run_id = old.run_key)
  BEGIN
    UPDATE orchestration_v2_projection_thread_item_counts
    SET item_count = item_count - old.item_count
    WHERE thread_id = old.thread_id;
    DELETE FROM orchestration_v2_projection_thread_item_counts
    WHERE thread_id = old.thread_id AND item_count <= 0;
  END;

CREATE TRIGGER orchestration_v2_thread_item_counts_run_insert
  AFTER INSERT ON orchestration_v2_projection_runs
  BEGIN
    INSERT INTO orchestration_v2_projection_thread_item_counts (thread_id, item_count)
    SELECT thread_id, COUNT(*)
    FROM orchestration_v2_projection_turn_items
    WHERE run_id = new.run_id
    GROUP BY thread_id
    ON CONFLICT (thread_id) DO UPDATE SET item_count = item_count + excluded.item_count;
  END;

CREATE TRIGGER orchestration_v2_thread_item_counts_run_delete
  AFTER DELETE ON orchestration_v2_projection_runs
  BEGIN
    UPDATE orchestration_v2_projection_thread_item_counts
    SET item_count = item_count - (
      SELECT COUNT(*)
      FROM orchestration_v2_projection_turn_items item
      WHERE item.run_id = old.run_id
        AND item.thread_id = orchestration_v2_projection_thread_item_counts.thread_id
    )
    WHERE thread_id IN (
      SELECT thread_id FROM orchestration_v2_projection_turn_items WHERE run_id = old.run_id
    );
    DELETE FROM orchestration_v2_projection_thread_item_counts
    WHERE item_count <= 0 AND thread_id IN (
      SELECT thread_id FROM orchestration_v2_projection_turn_items WHERE run_id = old.run_id
    );
  END;

CREATE VIRTUAL TABLE orchestration_v2_message_search USING fts5(
  text,
  content = '',
  contentless_delete = 1,
  tokenize = 'trigram remove_diacritics 1'
);

CREATE VIRTUAL TABLE orchestration_v2_message_cjk_search USING fts5(
  text,
  content = '',
  contentless_delete = 1,
  tokenize = 'unicode61'
);

CREATE TRIGGER orchestration_v2_message_search_insert
  AFTER INSERT ON orchestration_v2_projection_messages
  WHEN new.streaming = 0 AND json_valid(new.payload_json)
  BEGIN
    INSERT INTO orchestration_v2_message_search (rowid, text)
    SELECT new.rowid, COALESCE(new.search_text, json_extract(new.payload_json, '$.text'))
    WHERE json_extract(new.payload_json, '$.text') IS NOT NULL;
  END;

CREATE TRIGGER orchestration_v2_message_search_update
  AFTER UPDATE ON orchestration_v2_projection_messages
  WHEN old.streaming = 0 OR new.streaming = 0
  BEGIN
    DELETE FROM orchestration_v2_message_search WHERE rowid = old.rowid AND old.streaming = 0;
    INSERT INTO orchestration_v2_message_search (rowid, text)
    SELECT new.rowid, COALESCE(new.search_text, json_extract(new.payload_json, '$.text'))
    WHERE new.streaming = 0
      AND json_valid(new.payload_json)
      AND json_extract(new.payload_json, '$.text') IS NOT NULL;
  END;

CREATE TRIGGER orchestration_v2_message_search_delete
  AFTER DELETE ON orchestration_v2_projection_messages
  WHEN old.streaming = 0
  BEGIN
    DELETE FROM orchestration_v2_message_search WHERE rowid = old.rowid;
  END;

CREATE TRIGGER orchestration_v2_message_cjk_search_insert
  AFTER INSERT ON orchestration_v2_projection_messages
  WHEN new.cjk_bigrams IS NOT NULL AND new.streaming = 0 AND json_valid(new.payload_json)
  BEGIN
    INSERT INTO orchestration_v2_message_cjk_search (rowid, text)
    VALUES (new.rowid, new.cjk_bigrams);
  END;

CREATE TRIGGER orchestration_v2_message_cjk_search_update
  AFTER UPDATE ON orchestration_v2_projection_messages
  WHEN old.cjk_bigrams IS NOT NULL OR new.cjk_bigrams IS NOT NULL
  BEGIN
    DELETE FROM orchestration_v2_message_cjk_search
    WHERE rowid = old.rowid AND old.cjk_bigrams IS NOT NULL;
    INSERT INTO orchestration_v2_message_cjk_search (rowid, text)
    SELECT new.rowid, new.cjk_bigrams
    WHERE new.cjk_bigrams IS NOT NULL AND new.streaming = 0 AND json_valid(new.payload_json);
  END;

CREATE TRIGGER orchestration_v2_message_cjk_search_delete
  AFTER DELETE ON orchestration_v2_projection_messages
  WHEN old.cjk_bigrams IS NOT NULL
  BEGIN
    DELETE FROM orchestration_v2_message_cjk_search WHERE rowid = old.rowid;
  END;
