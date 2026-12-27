#!/usr/bin/env bash
set -euo pipefail

# Reusable real-artifact verification lever:
# 1. Boots a REAL live T3 Code server against an isolated temp base-dir
# 2. Runs `t3-importer apply` ONLINE while `t3 serve` is actively running (pass 1 + strict pass-2 0-mutation check)
# 3. Runs `t3-importer verify`
# 4. Decodes every imported project/thread/turn/settings via the SAME live `t3 serve` WITHOUT restarting it,
#    asserting zero SchemaError / SQLITE_BUSY log lines!

T3_BIN="${T3_BIN:-$HOME/.t3/bin/t3}"
IMPORTER_BIN="${IMPORTER_BIN:-$(cd "$(dirname "$0")/.." && pwd)/target/debug/t3-importer}"
PORT="${T3_VERIFY_PORT:-14873}"

for cmd in python3 sqlite3; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: required command '$cmd' not found in PATH" >&2
    exit 1
  fi
done
if [[ ! -x "$T3_BIN" ]]; then
  echo "ERROR: T3 binary not found at $T3_BIN" >&2
  exit 1
fi
if [[ ! -x "$IMPORTER_BIN" ]]; then
  echo "ERROR: t3-importer binary not found at $IMPORTER_BIN (run cargo build first)" >&2
  exit 1
fi

TMP_BASE="$(mktemp -d /tmp/t3-importer-verify-XXXXXX)"
SRV_PID=""
cleanup() {
  if [[ -n "$SRV_PID" ]]; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  if [[ "${KEEP_TMP:-0}" != "1" ]]; then
    rm -rf "$TMP_BASE"
  else
    echo "Kept temp dir: $TMP_BASE"
  fi
}
trap cleanup EXIT

export T3CODE_HOME="$TMP_BASE"
SRV_LOG="$TMP_BASE/t3-serve.log"
echo "==> [1/5] Booting real live T3 Code server on port $PORT in isolated $TMP_BASE"
"$T3_BIN" serve --base-dir "$TMP_BASE" --port "$PORT" >"$SRV_LOG" 2>&1 &
SRV_PID=$!

for _ in $(seq 1 60); do
  if [[ -f "$TMP_BASE/userdata/server-runtime.json" ]] && [[ -f "$TMP_BASE/userdata/statev2.sqlite" ]]; then
    break
  fi
  sleep 0.25
done
if [[ ! -f "$TMP_BASE/userdata/server-runtime.json" ]] || [[ ! -f "$TMP_BASE/userdata/statev2.sqlite" ]]; then
  echo "ERROR: T3 server failed to start; log:" >&2
  cat "$SRV_LOG" >&2
  exit 1
fi

echo "==> [2/5] Running t3-importer apply ONLINE (pass 1) while live T3 server is running: $*"
"$IMPORTER_BIN" --t3-home "$TMP_BASE" apply "$@"

echo "==> [3/5] Running t3-importer apply ONLINE (pass 2 — strict zero-mutation idempotency check)"
PASS2_JSON="$("$IMPORTER_BIN" --t3-home "$TMP_BASE" --json apply "$@")"
echo "$PASS2_JSON"
python3 - "$PASS2_JSON" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
assert data["mode"] == "online", f"expected online mode, got {data.get('mode')}"
assert data["created"] == 0, f"expected 0 created on pass 2, got {data['created']}"
assert data["updated"] == 0, f"expected 0 updated on pass 2, got {data['updated']}"
assert data["failed"] == 0, f"expected 0 failed on pass 2, got {data['failed']}"
assert data["noop"] == data["total_sessions"], f"expected all sessions noop, got {data['noop']}/{data['total_sessions']}"
totals = data["totals"]
nonzero = {k: v for k, v in totals.items() if v not in (0, False)}
assert not nonzero, f"expected zero mutations on pass 2, got {nonzero}"
print("PASS: Online Pass 2 confirmed 0 mutations across all tables and files!")
PY

echo "==> [4/5] Running t3-importer verify"
"$IMPORTER_BIN" --t3-home "$TMP_BASE" verify

echo "==> [5/5] Decoding imported threads via the SAME live T3 server (no restart!)"
PROJECTS=$(sqlite3 -readonly "$TMP_BASE/userdata/statev2.sqlite" "SELECT workspace_root FROM projection_projects WHERE deleted_at IS NULL AND project_id LIKE 't3-importer:%';")
while IFS= read -r ws; do
  [[ -z "$ws" ]] && continue
  echo "--- t3 thread list --project $ws ---"
  "$T3_BIN" thread list --project "$ws"
done <<< "$PROJECTS"

THREADS=$(sqlite3 -readonly "$TMP_BASE/userdata/statev2.sqlite" "SELECT thread_id FROM orchestration_v2_projection_threads WHERE deleted_at IS NULL AND thread_id LIKE 't3-importer:%' AND thread_id NOT LIKE 't3-importer:v1:subagent-thread:%';")
while IFS= read -r tid; do
  [[ -z "$tid" ]] && continue
  echo "--- t3 thread show $tid ---"
  SHOW_OUT="$("$T3_BIN" thread show "$tid")"
  printf '%s\n' "$SHOW_OUT" | sed -n '1,40p'
  echo "--- t3 thread configure $tid ---"
  "$T3_BIN" thread configure "$tid"
done <<< "$THREADS"

if grep -E "SchemaError|ProjectionStoreSetupError|ProjectionStoreReadError|SQLITE_BUSY" "$SRV_LOG" >/dev/null 2>&1; then
  echo "ERROR: Live T3 server reported schema/projection/SQLite errors!" >&2
  grep -n -C 3 -E "SchemaError|ProjectionStoreSetupError|ProjectionStoreReadError|SQLITE_BUSY" "$SRV_LOG" >&2
  exit 1
fi

echo "PASS: Real live T3 Code server handled online import and decoded all projects, threads, and settings cleanly with zero restart!"
