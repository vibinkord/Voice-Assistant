"""Typed configuration loading for Jarvis."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PACKAGE_DIR.parent
CONFIG_PATH = PACKAGE_DIR / "config.yaml"


@dataclass(frozen=True)
class Config:
    package_dir: Path
    workspace_dir: Path
    database_path: Path
    log_path: Path
    fast_model: str
    coding_model: str
    vision_model: str
    embedding_model: str
    groq_model: str
    groq_stt_model: str
    local_stt_model: str
    sample_rate: int
    wake_word: str
    wake_threshold: float
    barge_in_threshold: float
    silence_duration: float
    followup_timeout: float
    mic_device: int | None
    prefer_gpu_stt: bool
    cpu_threads: int
    use_groq_stt: bool
    piper_model: Path
    fallback_piper_model: Path
    piper_length_scale: float
    max_steps: int
    ollama_num_ctx: int
    memory_top_k: int
    default_weather_city: str
    groq_api_key: str | None


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def load_config(path: Path = CONFIG_PATH) -> Config:
    """Load YAML settings and environment overrides into a validated config."""
    package_dir = path.resolve().parent
    project_dir = package_dir.parent
    _load_dotenv(package_dir / ".env")
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = raw.get("models", {})
    audio = raw.get("audio", {})
    tts = raw.get("tts", {})
    agent = raw.get("agent", {})

    def resolve(value: str) -> Path:
        candidate = Path(value)
        return (package_dir / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()

    workspace = resolve(str(raw.get("workspace_dir", "..")))
    return Config(
        package_dir=package_dir,
        workspace_dir=workspace,
        database_path=resolve(str(raw.get("database_path", "data/memory.db"))),
        log_path=resolve(str(raw.get("log_path", "data/jarvis.log"))),
        fast_model=str(models.get("fast", "qwen2.5:3b")),
        coding_model=str(models.get("coding", "qwen2.5:3b")),
        vision_model=str(models.get("vision", agent.get("vision_model", "gemma4:e2b"))),
        embedding_model=str(models.get("embeddings", "nomic-embed-text")),
        groq_model=str(models.get("groq", "openai/gpt-oss-120b")),
        groq_stt_model=str(models.get("groq_stt", "whisper-large-v3-turbo")),
        local_stt_model=str(models.get("local_stt", "small.en")),
        sample_rate=int(audio.get("sample_rate", 16000)),
        wake_word=str(audio.get("wake_word", "hey_jarvis")),
        wake_threshold=float(audio.get("wake_threshold", 0.35)),
        barge_in_threshold=float(audio.get("barge_in_threshold", 0.55)),
        silence_duration=float(audio.get("silence_duration", 0.85)),
        followup_timeout=float(audio.get("followup_timeout", 5.5)),
        mic_device=audio.get("mic_device"),
        prefer_gpu_stt=bool(audio.get("prefer_gpu_stt", False)),
        cpu_threads=int(audio.get("cpu_threads", 10)),
        use_groq_stt=bool(audio.get("use_groq_stt", True)),
        piper_model=resolve(str(tts.get("piper_model", "../en_GB-alan-medium.onnx"))),
        fallback_piper_model=resolve(str(tts.get("fallback_model", "../en_US-lessac-medium.onnx"))),
        piper_length_scale=float(tts.get("length_scale", 0.75)),
        max_steps=int(agent.get("max_steps", 6)),
        ollama_num_ctx=int(agent.get("ollama_num_ctx", 4096)),
        memory_top_k=int(agent.get("memory_top_k", 5)),
        default_weather_city=str(agent.get("default_weather_city", "Coonoor")),
        groq_api_key=os.environ.get("GROQ_API_KEY") or None,
    )


CONFIG = load_config()
