# LLMServer

Local LLM inference server wrapping llama-server. Two instances: chat (Qwen3-Coder-30B) and embeddings (nomic-embed-text).

## Prerequisites

- `llama-server` installed (via `brew install llama.cpp` or build from source)
- Python 3.11+

## Setup

```bash
# Download models (~17GB total)
bash scripts/download_models.sh

# Or copy existing models into models/
cp /path/to/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf models/
cp /path/to/nomic-embed-text-v1.5.Q8_0.gguf models/
```

## Usage

```bash
# Start all servers
./start.sh start

# Status
./start.sh status

# Stop
./start.sh stop

# Individual server
./start.sh start --server chat
./start.sh stop --server embeddings
```

## Endpoints

| Server | Port | Model | Parallel |
|--------|------|-------|----------|
| chat | 8081 | Qwen3-Coder-30B-A3B (Q4_K_M, 17GB) | 4 |
| vision | 8083 | Qwen2.5-VL-3B (Q4_K_M, 1.8GB + mmproj 1.2GB) | 2 |
| embeddings | 8082 | nomic-embed-text-v1.5 (Q8_0, 139MB) | 8 |

```bash
# Chat
curl http://HOST:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local","messages":[{"role":"user","content":"Hello"}]}'

# Embeddings
curl http://HOST:8082/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"local","input":["Hello world"]}'

# Health
curl http://HOST:8081/health
```

## Python API

```python
from llm import get_server

# Chat
chat = get_server("chat")
response = chat.chat([{"role": "user", "content": "Hello"}])

# Embeddings
emb = get_server("embeddings")
vectors = emb.embed(["text1", "text2"])  # list of 768-dim floats
```

## Config

- Host: `0.0.0.0` (accessible from LAN)
- PID files: `~/.llm/`
- Logs: `~/.llm/logs/`
- Models: `models/` (gitignored)

## Resource Usage (M2 Ultra 128GB)

| Server | RAM | GPU |
|--------|-----|-----|
| chat (parallel=4) | ~22GB | 99 layers |
| vision (parallel=2) | ~4GB | 99 layers |
| embeddings (parallel=8) | ~500MB | 99 layers |
| **Total** | **~27GB** | all on GPU |

Plenty of headroom on 128GB for concurrent requests.
