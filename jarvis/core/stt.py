"""Groq speech recognition with local CPU Faster-Whisper fallback."""

from __future__ import annotations

import io
import logging
import wave

import numpy as np

from jarvis.core.config import Config, CONFIG

logger = logging.getLogger(__name__)

WHISPER_PROMPT = (
    "Jarvis, open calculator, close calculator, open VS Code, browser, notepad, terminal, "
    "Spotify, file explorer, check GPU stats, what time is it, search for, weather, tech news, "
    "set a timer, remind me, set an alarm, volume up, mute, play pause, lock PC, look at my screen, "
    "what did I copy, remember that, forget that, go to sleep, shut down Jarvis."
)


class SpeechRecognizer:
    def __init__(self, config: Config = CONFIG) -> None:
        self.config = config
        self._local_model = None
        self._groq_client = None
        if config.use_groq_stt and config.groq_api_key:
            try:
                from groq import Groq

                self._groq_client = Groq(api_key=config.groq_api_key)
            except Exception:
                logger.exception("Could not initialize Groq STT client; local STT remains available")

    def _get_local_model(self):
        if self._local_model is None:
            from faster_whisper import WhisperModel

            device = "cpu"
            compute_type = "int8"
            if self.config.prefer_gpu_stt:
                try:
                    import ctypes

                    if hasattr(ctypes, "WinDLL"):
                        ctypes.WinDLL("cublas64_12.dll")
                        device, compute_type = "cuda", "int8_float16"
                except OSError:
                    logger.warning("CUDA STT libraries unavailable; using CPU Whisper")
            self._local_model = WhisperModel(
                self.config.local_stt_model,
                device=device,
                compute_type=compute_type,
                cpu_threads=self.config.cpu_threads,
            )
            logger.info("Loaded local Whisper model on %s", device)
        return self._local_model

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size < self.config.sample_rate // 2:
            return ""
        if self._groq_client is not None:
            try:
                buffer = io.BytesIO()
                with wave.open(buffer, "wb") as file:
                    file.setnchannels(1)
                    file.setsampwidth(2)
                    file.setframerate(self.config.sample_rate)
                    file.writeframes(audio.astype(np.int16).tobytes())
                response = self._groq_client.audio.transcriptions.create(
                    file=("speech.wav", buffer.getvalue()),
                    model=self.config.groq_stt_model,
                    prompt=WHISPER_PROMPT,
                    language="en",
                    temperature=0.0,
                    response_format="text",
                )
                return str(response).strip()
            except Exception:
                logger.exception("Groq transcription failed; falling back to local Whisper")

        local_audio = audio.flatten().astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(local_audio)))
        if peak > 0.01:
            local_audio = local_audio / peak * 0.9
        segments, _ = self._get_local_model().transcribe(
            local_audio,
            beam_size=2,
            language="en",
            initial_prompt=WHISPER_PROMPT,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400, "threshold": 0.25, "speech_pad_ms": 400},
            condition_on_previous_text=False,
        )
        return " ".join(segment.text for segment in segments).strip()
