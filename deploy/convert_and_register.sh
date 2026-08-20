#!/bin/bash
# Convert the trained PEFT LoRA adapter to GGUF and register it with Ollama.
#
# Ollama's ADAPTER directive needs GGUF; the training output is HuggingFace
# PEFT safetensors, so a conversion step is required. llama.cpp ships the
# converter, and its gguf-py package is the only extra dependency.
set -euo pipefail

ADAPTER_DIR="${ADAPTER_DIR:-$HOME/openbrain-finetune-work/adapters/openbrain-classifier}"
LLAMA_CPP="${LLAMA_CPP:-$HOME/llama.cpp}"
VENV="${VENV:-$HOME/finetune-venv}"
OUT_GGUF="${OUT_GGUF:-$HOME/openbrain-classifier-lora-f16.gguf}"
MODEL_NAME="${MODEL_NAME:-openbrain-classifier}"

# The converter needs the base model the adapter was trained against, to
# resolve tensor shapes. It is already in the HF cache from training.
BASE=$(ls -d "$HOME"/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/*/ | head -1)

if [ ! -d "$LLAMA_CPP" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP"
fi
"$VENV/bin/pip" install -q -e "$LLAMA_CPP/gguf-py"

"$VENV/bin/python" "$LLAMA_CPP/convert_lora_to_gguf.py" \
    "$ADAPTER_DIR" --base "$BASE" --outfile "$OUT_GGUF" --outtype f16

# IPv4 loopback is firewalled on this host; IPv6 works.
export OLLAMA_HOST="${OLLAMA_HOST:-http://[::1]:11434}"
ollama create "$MODEL_NAME" -f "$(dirname "$0")/Modelfile"
ollama list
