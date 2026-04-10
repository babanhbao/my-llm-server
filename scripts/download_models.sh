#!/usr/bin/env bash
# Download all required GGUF models into models/
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODELS_DIR="${SCRIPT_DIR}/../models"
mkdir -p "$MODELS_DIR"

echo "=== Downloading LLM models ==="
echo "Target: $MODELS_DIR"
echo ""

# ── Qwen3-Coder-30B (chat) ──
CHAT_MODEL="Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"
CHAT_URL="https://huggingface.co/bartowski/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"

if [ -f "$MODELS_DIR/$CHAT_MODEL" ]; then
    echo "[chat] $CHAT_MODEL already exists ($(du -h "$MODELS_DIR/$CHAT_MODEL" | cut -f1))"
else
    echo "[chat] Downloading $CHAT_MODEL (~17GB)..."
    curl -L --progress-bar -o "$MODELS_DIR/$CHAT_MODEL" "$CHAT_URL"
    echo "[chat] Done: $(du -h "$MODELS_DIR/$CHAT_MODEL" | cut -f1)"
fi

echo ""

# ── nomic-embed-text (embeddings) ──
EMBED_MODEL="nomic-embed-text-v1.5.Q8_0.gguf"
EMBED_URL="https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q8_0.gguf"

if [ -f "$MODELS_DIR/$EMBED_MODEL" ]; then
    echo "[embeddings] $EMBED_MODEL already exists ($(du -h "$MODELS_DIR/$EMBED_MODEL" | cut -f1))"
else
    echo "[embeddings] Downloading $EMBED_MODEL (~139MB)..."
    curl -L --progress-bar -o "$MODELS_DIR/$EMBED_MODEL" "$EMBED_URL"
    echo "[embeddings] Done: $(du -h "$MODELS_DIR/$EMBED_MODEL" | cut -f1)"
fi

echo ""

# ── Qwen2.5-VL-3B (vision) ──
VL_MODEL="Qwen2.5-VL-3B-Instruct-q4_k_m.gguf"
VL_URL="https://huggingface.co/bartowski/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen2.5-VL-3B-Instruct-q4_k_m.gguf"

if [ -f "$MODELS_DIR/$VL_MODEL" ]; then
    echo "[vision] $VL_MODEL already exists ($(du -h "$MODELS_DIR/$VL_MODEL" | cut -f1))"
else
    echo "[vision] Downloading $VL_MODEL (~1.8GB)..."
    curl -L --progress-bar -o "$MODELS_DIR/$VL_MODEL" "$VL_URL"
    echo "[vision] Done: $(du -h "$MODELS_DIR/$VL_MODEL" | cut -f1)"
fi

MMPROJ_MODEL="Qwen2.5-VL-3B-Instruct-mmproj-f16.gguf"
MMPROJ_URL="https://huggingface.co/bartowski/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen2.5-VL-3B-Instruct-mmproj-f16.gguf"

if [ -f "$MODELS_DIR/$MMPROJ_MODEL" ]; then
    echo "[vision] $MMPROJ_MODEL already exists ($(du -h "$MODELS_DIR/$MMPROJ_MODEL" | cut -f1))"
else
    echo "[vision] Downloading $MMPROJ_MODEL (~1.2GB)..."
    curl -L --progress-bar -o "$MODELS_DIR/$MMPROJ_MODEL" "$MMPROJ_URL"
    echo "[vision] Done: $(du -h "$MODELS_DIR/$MMPROJ_MODEL" | cut -f1)"
fi

echo ""
echo "=== All models ready ==="
ls -lh "$MODELS_DIR"/*.gguf
