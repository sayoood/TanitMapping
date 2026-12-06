#!/usr/bin/env bash
# Mirror the repo to thor3 (code only). Usage: bash sync.sh
set -euo pipefail
cd "$(dirname "$0")"
tar --exclude=frontend/node_modules --exclude=frontend/dist --exclude=__pycache__ --exclude=.git -czf - . | ssh tsf-thor 'mkdir -p ~/sam3_map_gt/workspace/TanitMapping && tar xzf - -C ~/sam3_map_gt/workspace/TanitMapping'
