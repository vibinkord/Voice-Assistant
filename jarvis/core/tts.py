"""Sentence-streaming Piper speech synthesis with interruption support."""

from __future__ import annotations

import logging
import re
import threading
import time

import numpy as np
import sounddevice as sd
from piper.voice import PiperVoice

from jarvis.core.audio import AudioService
from jarvis.core.config import Config, CONFIG

logger = logging.getLogger(__name__)


class SpeechSynthesizer:
    def __init__(self, audio: AudioService, config: Config = CONFIG) -> None:
        self.audio = audio
        self.config = config
        voice_path = config.piper_model if config.piper_model.exists() else config.fallback_piper_model
        if not voice_path.exists():
            raise FileNotFoundError(f"Piper voice not found: {config.piper_model} or {config.fallback_piper_model}")
        self.voice = PiperVoice.load(str(voice_path))
        self.voice.config.length_scale = config.piper_length_scale
        self.barge_event = threading.Event()

    def play_chime(self) -> None:
        sample_rate = 22050
        first = np.sin(2 * np.pi * 660 * np.linspace(0, 0.14, int(sample_rate * 0.14), False))
        second = np.sin(2 * np.pi * 880 * np.linspace(0, 0.22, int(sample_rate * 0.22), False))
        first *= np.linspace(1.0, 0.2, len(first))
        second *= np.linspace(1.0, 0.0, len(second))
        gap = np.zeros(int(sample_rate * 0.05))
        chime = (np.concatenate([first, gap, second]) * 0.25 * 32767).astype(np.int16)
        try:
            sd.play(chime, samplerate=sample_rate, blocking=True)
        except Exception:
            logger.exception("Timer chime playback failed")
            raise

    def speak(self, text: str, allow_barge_in: bool = True) -> bool:
        clean = re.sub(r"[*_`#]+", "", text).strip()
        if not clean:
            return True
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", clean)
            if sentence.strip()
        ] or [clean]
        self.barge_event.clear()
        self.audio._emit("state_changed", "SPEAKING")
        self.audio._emit("subtitle_changed", f"Jarvis: {clean}")
        rate = self.voice.config.sample_rate
        hop = max(1, int(rate * 0.03))
        monitor_stop, monitor = (
            self.audio.start_barge_monitor(self.barge_event)
            if allow_barge_in
            else (threading.Event(), None)
        )
        time.sleep(0.05)
        completed = True
        try:
            with sd.OutputStream(samplerate=rate, channels=1, dtype="int16") as output:
                for sentence in sentences:
                    for chunk in self.voice.synthesize(sentence):
                        if self.barge_event.is_set() or self.audio.shutdown_event.is_set():
                            completed = False
                            break
                        samples = chunk.audio_int16_array
                        for offset in range(0, len(samples), hop):
                            if self.barge_event.is_set() or self.audio.shutdown_event.is_set():
                                completed = False
                                break
                            frame = samples[offset : offset + hop]
                            self.audio._emit("level_changed", min(1.0, float(np.abs(frame).mean()) / 5500.0))
                            output.write(frame)
                        if not completed:
                            break
                    if not completed:
                        break
        except Exception:
            logger.exception("Piper playback failed")
            raise
        finally:
            monitor_stop.set()
            if monitor:
                monitor.join(timeout=0.5)
            self.audio._emit("level_changed", 0.0)
        return completed

    @staticmethod
    def spoken_summary(text: str) -> str:
        no_code = re.sub(r"```.*?```", "", text, flags=re.S)
        plain = re.sub(r"[*_`#>\[\]()]", "", no_code)
        sentences = re.split(r"(?<=[.!?])\s+", " ".join(plain.split()))
        return " ".join([sentence for sentence in sentences if sentence][:2])[:500]
