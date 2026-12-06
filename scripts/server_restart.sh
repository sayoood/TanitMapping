#!/usr/bin/env bash
# Restart the tool server (localhost only).  Usage: bash scripts/server_restart.sh [port]
cd "$(dirname "$0")/.."
PORT=${1:-8790}
pkill -f "^../../venv/bin/python -m tanitmap.server.app" || true
sleep 1
(setsid nohup ../../venv/bin/python -m tanitmap.server.app --host 127.0.0.1 --port "$PORT" > ../../logs/server.log 2>&1 < /dev/null &)
for i in $(seq 1 30); do curl -s "localhost:$PORT/api/meta" > /dev/null && echo "server up on 127.0.0.1:$PORT" && exit 0; sleep 1; done
echo "server failed"; tail -20 ../../logs/server.log; exit 1
