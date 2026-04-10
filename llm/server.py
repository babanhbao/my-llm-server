"""Local LLM server manager — wraps llama-server as Manageable resources.

Manages three llama-server instances:
- chat: Qwen3-Coder-30B on port 8081
- vision: Qwen2.5-VL-3B on port 8083 (multimodal, image+text)
- embeddings: nomic-embed-text on port 8082

Each has:
- start/stop/restart
- health check
- Manageable protocol for memctl integration
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from dataclasses import dataclass

_LLM_DIR = Path.home() / ".llm"
_MODELS_DIR = Path(__file__).parent.parent / "models"

SERVERS = {
    "chat": {
        "model": str(_MODELS_DIR / "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"),
        "port": 8081,
        "context": 8192,
        "gpu_layers": 99,
        "parallel": 4,
        "embedding": False,
        "estimated_mb": 18000,
    },
    "vision": {
        "model": str(_MODELS_DIR / "Qwen2.5-VL-3B-Instruct-q4_k_m.gguf"),
        "mmproj": str(_MODELS_DIR / "Qwen2.5-VL-3B-Instruct-mmproj-f16.gguf"),
        "port": 8083,
        "context": 4096,
        "gpu_layers": 99,
        "parallel": 2,
        "embedding": False,
        "estimated_mb": 3000,
    },
    "embeddings": {
        "model": str(_MODELS_DIR / "nomic-embed-text-v1.5.Q8_0.gguf"),
        "port": 8082,
        "context": 8192,
        "gpu_layers": 99,
        "parallel": 8,
        "embedding": True,
        "estimated_mb": 200,
    },
}


@dataclass
class LLMServerConfig:
    model_path: str = ""
    mmproj_path: str = ""
    host: str = "0.0.0.0"
    port: int = 8081
    context_size: int = 8192
    gpu_layers: int = 99
    parallel: int = 4
    embedding: bool = False

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def health_url(self) -> str:
        return f"{self.base_url}/health"

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    @property
    def embeddings_url(self) -> str:
        return f"{self.base_url}/v1/embeddings"


class LLMServer:
    """Manages a local llama-server process.

    Implements Manageable protocol:
      - name: str
      - estimated_mb: int
      - _ensure_loaded() / unload()
    """

    def __init__(self, name: str = "chat", config: LLMServerConfig | None = None) -> None:
        self.name = f"llm-{name}"
        self._server_name = name
        self._pid_file = _LLM_DIR / f"{name}-server.pid"
        self._log_file = _LLM_DIR / "logs" / f"{name}-server.log"

        if config:
            self._config = config
        elif name in SERVERS:
            s = SERVERS[name]
            self._config = LLMServerConfig(
                model_path=s["model"], mmproj_path=s.get("mmproj", ""),
                port=s["port"], context_size=s["context"],
                gpu_layers=s["gpu_layers"], parallel=s.get("parallel", 4),
                embedding=s["embedding"],
            )
        else:
            self._config = LLMServerConfig()

        self.estimated_mb = SERVERS.get(name, {}).get("estimated_mb", 1000)
        self._process: subprocess.Popen | None = None

    # ── Manageable protocol ──

    def _ensure_loaded(self) -> None:
        self.start()

    def unload(self) -> None:
        self.stop()

    # ── Public API ──

    def start(self, timeout_sec: int = 60) -> bool:
        if self.is_running():
            return True

        model = Path(self._config.model_path)
        if not model.exists():
            raise FileNotFoundError(f"Model not found: {model}")

        if not _find_llama_server():
            raise FileNotFoundError("llama-server not found in PATH")

        _LLM_DIR.mkdir(parents=True, exist_ok=True)
        self._log_file.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "llama-server",
            "-m", str(model),
            "--host", self._config.host,
            "--port", str(self._config.port),
            "-c", str(self._config.context_size),
            "-ngl", str(self._config.gpu_layers),
            "--parallel", str(self._config.parallel),
        ]
        if self._config.embedding:
            cmd.append("--embedding")
        if self._config.mmproj_path:
            cmd.extend(["--mmproj", self._config.mmproj_path])

        log_fh = open(self._log_file, "a")
        self._process = subprocess.Popen(cmd, stdout=log_fh, stderr=log_fh)
        self._pid_file.write_text(str(self._process.pid))

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            time.sleep(2)
            if self.is_healthy():
                return True

        self.stop()
        raise RuntimeError(f"{self.name} failed to start within {timeout_sec}s. Check {self._log_file}")

    def stop(self) -> None:
        pid = self._read_pid()
        if pid:
            try:
                os.kill(pid, signal.SIGTERM)
                for _ in range(10):
                    try:
                        os.kill(pid, 0)
                        time.sleep(1)
                    except OSError:
                        break
                else:
                    os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        self._pid_file.unlink(missing_ok=True)
        self._process = None

    def restart(self) -> bool:
        self.stop()
        return self.start()

    def is_running(self) -> bool:
        pid = self._read_pid()
        if not pid:
            return False
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            self._pid_file.unlink(missing_ok=True)
            return False

    def is_healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self._config.health_url, timeout=2) as resp:
                return json.loads(resp.read()).get("status") == "ok"
        except Exception:
            return False

    def status(self) -> dict:
        running = self.is_running()
        return {
            "name": self._server_name,
            "running": running,
            "healthy": self.is_healthy() if running else False,
            "pid": self._read_pid(),
            "url": self._config.base_url,
            "model": Path(self._config.model_path).name,
            "port": self._config.port,
            "parallel": self._config.parallel,
            "embedding": self._config.embedding,
        }

    def chat(self, messages: list[dict], temperature: float = 0.1, max_tokens: int = 4096) -> str:
        self._ensure_loaded()
        body = json.dumps({"model": "local", "messages": messages,
                           "temperature": temperature, "max_tokens": max_tokens}).encode()
        req = urllib.request.Request(self._config.chat_url, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read())["choices"][0]["message"]["content"].strip()

    def embed(self, text: str | list[str]) -> list[list[float]]:
        """Get embeddings. Only works if server started with --embedding."""
        self._ensure_loaded()
        if isinstance(text, str):
            text = [text]
        body = json.dumps({"input": text, "model": "local"}).encode()
        req = urllib.request.Request(self._config.embeddings_url, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        return [item["embedding"] for item in data["data"]]

    def _read_pid(self) -> int | None:
        if not self._pid_file.exists():
            return None
        try:
            return int(self._pid_file.read_text().strip())
        except (ValueError, OSError):
            return None


def _find_llama_server() -> str | None:
    import shutil
    return shutil.which("llama-server")


def get_server(name: str = "chat") -> LLMServer:
    """Get a named server instance."""
    return LLMServer(name=name)


# ── CLI ──

def main() -> None:
    import sys

    args = sys.argv[1:]
    cmd = args[0] if args else "status"

    # Parse --server flag
    server_name = "all"
    for i, a in enumerate(args):
        if a == "--server" and i + 1 < len(args):
            server_name = args[i + 1]
            args = args[:i] + args[i+2:]
            cmd = args[0] if args else "status"
            break

    if server_name == "all":
        names = list(SERVERS.keys())
    else:
        names = [server_name]

    if cmd == "start":
        for name in names:
            server = LLMServer(name=name)
            print(f"Starting {server.name} ({Path(server._config.model_path).name})...")
            server.start()
            s = server.status()
            print(f"  Running: PID {s['pid']}, {s['url']}, parallel={s['parallel']}")

    elif cmd == "stop":
        for name in names:
            server = LLMServer(name=name)
            print(f"Stopping {server.name}...")
            server.stop()
            print(f"  Stopped")

    elif cmd == "restart":
        for name in names:
            server = LLMServer(name=name)
            print(f"Restarting {server.name}...")
            server.restart()
            s = server.status()
            print(f"  Running: PID {s['pid']}, {s['url']}, parallel={s['parallel']}")

    elif cmd == "status":
        for name in list(SERVERS.keys()):
            server = LLMServer(name=name)
            s = server.status()
            if s["running"]:
                health = "healthy" if s["healthy"] else "not responding"
                mode = "embedding" if s["embedding"] else "chat"
                print(f"[{name}] running (PID {s['pid']}, {health}, {mode}, parallel={s['parallel']})")
                print(f"  {s['url']}  Model: {s['model']}")
            else:
                print(f"[{name}] not running")

    else:
        print("Usage: python -m llm {start|stop|restart|status} [--server chat|embeddings|all]")
        sys.exit(1)


if __name__ == "__main__":
    main()
