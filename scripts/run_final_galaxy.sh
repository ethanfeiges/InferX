#!/usr/bin/env bash
# The final comparison on the Galaxy S25: the same held-out data and systems as run_final.sh, with phi-3.5
# and the trained controller on the phone's NPU (--galaxy). mem0 is left out: it needs its own local LLM
# server, which the phone doesn't have. It can run while run_final.sh is going, since the laptop only
# tokenizes and pools here; speed is not a goal, so sharing the laptop doesn't matter.
#
# Usage: [DATA=data/assistant/test_hard.json] bash scripts/run_final_galaxy.sh [cloud URL] [cloud model]
# DATA picks the test set; the default is the first one, data/assistant/test.json.
# The cloud is Claude Sonnet 5.5 by default, as in run_final.sh. The key is read from INFERX_CLOUD_API_KEY,
# which the user saves themselves. Expected cost: about the same as run_final.sh's non-mem0 systems.
set -euo pipefail
cd "$(dirname "$0")/.."
exec > >(tee -a runs/final_galaxy.log) 2>&1  # progress log, read while the run goes
echo "FINAL_GALAXY_START $(date -Iseconds) ${DATA:-data/assistant/test.json}"
# Keep Windows from idle-sleeping until this script ends (changes no settings; a closed lid or Sleep still sleeps).
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/keep_awake.ps1 &
AWAKE=$!
trap 'kill $AWAKE 2>/dev/null || true' EXIT
CLOUD="${1:-https://api.anthropic.com/v1}"
CLOUD_MODEL="${2:-claude-sonnet-5-5}"
MODEL="phi-3.5-mini-instruct-genie"
DATA="${DATA:-data/assistant/test.json}"
TOKENIZER="$HOME/.foundry/cache/models/Microsoft/phi-3.5-mini-instruct-qnn-npu-3/v3/tokenizer.json"
SYSTEMS="plain_retrieval,full_context,local_memory,decoupled,trained"
run() {  # data, conversation
  .venv/Scripts/python scripts/run_locomo.py --galaxy --model "$MODEL" --tokenizer "$TOKENIZER" --data "$1" \
    --conversation "$2" --cloud gate --cloud-url "$CLOUD" --cloud-model "$CLOUD_MODEL" --allow-remote \
    --systems "$SYSTEMS" < /dev/null
}
retry() {  # one retry, for a dropped USB link or a run folder name taken by the laptop run in the same second
  run "$@" || { echo "RETRY $* after a failure, $(date -Iseconds)"; sleep 30; run "$@"; }
}
for user in $(seq 0 9); do
  retry "$DATA" "$user"
done
# LoCoMo was dropped on 2026-12-02, after conversations 2 and 3: its facts rarely change, so it can't
# test the controller's main claim. See the README.
echo FINAL_GALAXY_DONE
