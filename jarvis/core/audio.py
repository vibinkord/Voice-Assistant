"""OpenWakeWord listening, mic calibration, VAD capture, and barge-in."""

from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np
import sounddevice as sd
from openwakeword.model import Model as WakeWordModel

from jarvis.core.config import Config, CONFIG

logger = logging.getLogger(__name__)


class AudioService:
    def __init__(
        self,
        shutdown_event: threading.Event,
        config: Config = CONFIG,
        bridge: object | None = None,
    ) -> None:
        self.shutdown_event = shutdown_event
        self.config = config
        self.bridge = bridge
        self.wake_model = WakeWordModel(
            wakeword_models=[config.wake_word], inference_framework="onnx"
        )
        self._last_calibration = 0.0
        self._threshold = 120
        self._calibration_lock = threading.Lock()

    def _emit(self, signal: str, value: object) -> None:
        target = getattr(self.bridge, signal, None) if self.bridge else None
        if target is not None:
            target.emit(value)

    def calibrate(self, force: bool = False) -> int:
        with self._calibration_lock:
            if not force and time.time() - self._last_calibration < 300:
                return self._threshold
            samples = sd.rec(
                int(self.config.sample_rate * 0.8),
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="int16",
                device=self.config.mic_device,
                blocking=True,
            )
            ambient = int(np.abs(samples).mean())
            self._threshold = max(120, int(ambient * 2.2))
            self._last_calibration = time.time()
            logger.info("Microphone calibrated: ambient=%s threshold=%s", ambient, self._threshold)
            return self._threshold

    def wait_for_wake(
        self,
        manual_wake_event: threading.Event | None = None,
        alerts: queue.Queue[str] | None = None,
    ) -> bool:
        self._emit("state_changed", "SLEEPING")
        self._emit("subtitle_changed", "Say 'Hey Jarvis' to wake...")
        self.wake_model.reset()
        hits = 0
        with sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=1,
            dtype="int16",
            device=self.config.mic_device,
        ) as stream:
            while not self.shutdown_event.is_set():
                if alerts is not None and not alerts.empty():
                    return False
                if manual_wake_event and manual_wake_event.is_set():
                    manual_wake_event.clear()
                    return True
                chunk, _ = stream.read(1280)
                score = self.wake_model.predict(chunk.flatten())[self.config.wake_word]
                hits = hits + 1 if score >= self.config.wake_threshold else 0
                if hits >= 2:
                    return True
        return False

    def record_command(
        self,
        timeout: float | None = None,
        max_wait: float = 8.0,
        max_len: float = 15.0,
    ) -> np.ndarray | None:
        self._emit("state_changed", "LISTENING")
        threshold = self.calibrate()
        wait_limit = timeout if timeout is not None else max_wait
        chunks: list[np.ndarray] = []
        preroll: list[np.ndarray] = []
        started = False
        silent_chunks = 0
        speech_started_at = 0.0
        start = time.monotonic()
        silence_limit = max(1, int(self.config.silence_duration / 0.08))

        with sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=1,
            dtype="int16",
            device=self.config.mic_device,
        ) as stream:
            while not self.shutdown_event.is_set():
                chunk, _ = stream.read(1280)
                volume = int(np.abs(chunk).mean())
                self._emit("level_changed", min(1.0, volume / max(1500.0, threshold * 4.0)))
                if volume > threshold:
                    if not started:
                        started = True
                        speech_started_at = time.monotonic()
                        chunks.extend(preroll)
                    silent_chunks = 0
                    chunks.append(chunk.copy())
                elif started:
                    silent_chunks += 1
                    chunks.append(chunk.copy())
                    if silent_chunks >= silence_limit:
                        break
                else:
                    preroll = (preroll + [chunk.copy()])[-8:]
                    if time.monotonic() - start > wait_limit:
                        self._emit("level_changed", 0.0)
                        return None
                if started and time.monotonic() - speech_started_at > max_len:
                    break
        self._emit("level_changed", 0.0)
        return np.concatenate(chunks, axis=0) if chunks else None

    def start_barge_monitor(self, barge_event: threading.Event) -> tuple[threading.Event, threading.Thread | None]:
        stopped = threading.Event()
        self.wake_model.reset()

        def monitor() -> None:
            hits = 0
            try:
                with sd.InputStream(
                    samplerate=self.config.sample_rate,
                    channels=1,
                    dtype="int16",
                    device=self.config.mic_device,
                ) as stream:
                    while not stopped.is_set() and not self.shutdown_event.is_set():
                        chunk, _ = stream.read(1280)
                        score = self.wake_model.predict(chunk.flatten())[self.config.wake_word]
                        hits = hits + 1 if score >= self.config.barge_in_threshold else 0
                        if hits >= 2:
                            logger.info("Barge-in detected")
                            barge_event.set()
                            return
            except Exception:
                logger.exception("Barge-in monitor failed")

        worker = threading.Thread(target=monitor, name="jarvis-barge-in", daemon=True)
        worker.start()
        return stopped, worker
