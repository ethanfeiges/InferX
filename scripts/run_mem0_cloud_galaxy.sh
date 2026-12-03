#!/usr/bin/env bash
# mem0's cloud service on the 10 held-out test users, with phi answering on the Galaxy S25. mem0's servers
# do all memory work, so every message is sent to mem0. Needs MEM0_API_KEY and INFERX_CLOUD_API_KEY,
# saved by the user, and the .venv-mem0 environment.
#
# Usage: bash scripts/run_mem0_cloud_galaxy.sh [first user] [last user]
set -euo pipefail
cd "$(dirname "$0")/.."
exec > >(tee -a runs/mem0_cloud_galaxy.log) 2>&1
TOKENIZER="$HOME/.foundry/cache/models/Microsoft/phi-3.5-mini-instruct-qnn-npu-3/v3/tokenizer.json"
for user in $(seq "${1:-0}" "${2:-9}"); do
  .venv-mem0/Scripts/python scripts/run_locomo.py --galaxy --model phi-3.5-mini-instruct-genie --tokenizer "$TOKENIZER" \
    --data data/assistant/test.json --conversation "$user" --cloud gate --cloud-url https://api.anthropic.com/v1 \
    --cloud-model claude-sonnet-5-5 --allow-remote --systems mem0_cloud < /dev/null
done
echo MEM0_CLOUD_DONE
