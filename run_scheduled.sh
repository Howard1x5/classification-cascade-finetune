#!/bin/bash
# Fires nightly via cron at 5pm. Night 1: no checkpoint yet -> trains epoch 1 fresh.
# Night 2: checkpoint from night 1 found -> resumes and trains epoch 2. After that,
# EPOCHS_DONE marks it complete and this becomes a no-op on any later firing.
set -uo pipefail

cd ~/openbrain-finetune-work
source ~/finetune-venv/bin/activate

ADAPTER_DIR="adapters/openbrain-classifier"
LOG="train_$(date +%Y%m%d_%H%M%S).log"

if [ -f "$ADAPTER_DIR/EPOCHS_DONE" ] && [ "$(cat "$ADAPTER_DIR/EPOCHS_DONE")" = "2" ]; then
    echo "$(date): both epochs already complete, nothing to do" >> scheduled_runs.log
    exit 0
fi

if ls "$ADAPTER_DIR"/checkpoint-* >/dev/null 2>&1; then
    export TARGET_EPOCHS=2
    echo "$(date): checkpoint found, resuming for epoch 2" >> scheduled_runs.log
else
    export TARGET_EPOCHS=1
    echo "$(date): no checkpoint, starting epoch 1 fresh" >> scheduled_runs.log
fi

sudo systemctl stop ollama
cleanup() {
    sudo systemctl start ollama
    echo "$(date): ollama restarted, run finished (exit $1)" >> scheduled_runs.log
}
trap 'cleanup $?' EXIT

python3 train_qlora.py > "$LOG" 2>&1
