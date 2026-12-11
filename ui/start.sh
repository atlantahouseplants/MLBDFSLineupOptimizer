#!/usr/bin/env bash
set -euo pipefail

# MLB DFS 2027 Command Center Launcher (Single-origin on http://127.0.0.1:8766)
# Runs side-by-side with NFL Command Center (:8765).
# Optional LAN access: ./ui/start.sh --host 0.0.0.0

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="127.0.0.1"
PORT="8766"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="${2:?Missing value for --host}"
      shift 2
      ;;
    --port)
      PORT="${2:?Missing value for --port}"
      shift 2
      ;;
    *)
      echo "Unknown option: $1 (supported: --host <addr>, --port <port>)" >&2
      exit 2
      ;;
  esac
done

PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: Repo virtualenv not found at $PYTHON_BIN" >&2
  exit 1
fi

FRONTEND_DIR="$REPO_ROOT/ui/frontend"
if [[ ! -f "$FRONTEND_DIR/dist/index.html" ]]; then
  echo "[mlb-ui] Building frontend bundle..."
  (cd "$FRONTEND_DIR" && npm run build)
fi

echo "[mlb-ui] Launching MLB DFS 2027 Command Center at http://${HOST}:${PORT}"
exec env -u PYTHONPATH MLB_UI_HOST="$HOST" MLB_UI_PORT="$PORT" "$PYTHON_BIN" -m uvicorn ui.backend.app.main:app \
  --app-dir "$REPO_ROOT" \
  --host "$HOST" \
  --port "$PORT"
