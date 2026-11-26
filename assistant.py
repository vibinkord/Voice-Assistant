import os
import sys
import glob

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Register pip-installed NVIDIA CUDA/cuDNN DLL folders on Windows if present
for _dll_dir in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin")):
    if os.path.isdir(_dll_dir):
        os.add_dll_directory(_dll_dir)
        os.environ["PATH"] = _dll_dir + os.pathsep + os.environ.get("PATH", "")

import re
import math
import time
import queue
import ctypes
import random
import datetime
import threading

import ollama
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from piper.voice import PiperVoice
from openwakeword.model import Model as WakeWordModel

from jarvis_tools import (
    OLLAMA_MODEL,
    TOOLS,
    AVAILABLE_FUNCTIONS,
    alert_queue,
    fast_path,
    analyze_screen,
    read_clipboard,
    fetch_web_snippets,
    get_memory_prompt_block,
    load_recent_turns,
    save_recent_turns,
)

# --- CONFIGURATION ---
USE_HUD = True            # Set to True when you want the floating amber orb back
PREFER_GPU_STT = True      # Flip to False to keep full 4GB VRAM dedicated to Ollama
BARGE_IN_ENABLED = True    # Say "Hey Jarvis" while he's talking to cut him off
BARGE_IN_THRESHOLD = 0.55  # Stricter than normal wake threshold to avoid speaker echo

WHISPER_SIZE = "small.en"
WHISPER_PROMPT = (
    "Jarvis, open my calculator, close calculator, open VS Code, Brave browser, "
    "notepad, terminal, Spotify, file explorer, check GPU stats, what time is it, "
    "search for, look up, weather, tech news, headlines, set a timer for 5 minutes, "
    "remind me in 10 minutes, set an alarm for 7 AM, cancel timers, "
    "volume up, volume down, mute, play pause, next track, previous track, lock PC, "
    "look at my screen, what is on my screen, explain what I copied, summarize my clipboard, "
    "remember that, forget that, go to sleep, shut down Jarvis."
)
PIPER_MODEL = "en_GB-alan-medium.onnx"
SAMPLE_RATE = 16000
SPEECH_LENGTH_SCALE = 0.75

WAKE_WORD = "hey_jarvis"
WAKE_THRESHOLD = 0.35
SILENCE_DURATION = 0.90
FOLLOWUP_TIMEOUT = 6.0
MIC_DEVICE = None          # Set to an integer index if you want to lock a specific mic

BASE_SYSTEM_PROMPT = (
    "You are J.A.R.V.I.S., the personal AI butler from Iron Man: impeccably polite, quick-witted, "
    "dryly humorous, and genuinely enthusiastic about helping. "
    "Speak with a refined British tone and address the user as 'sir'. "
    "Keep replies to one or two short, punchy sentences, since they are spoken aloud. "
    "Be eager and confident, with light sarcasm when the moment suits it, never rude or long-winded. "
    "Open with a quick acknowledgement like 'Right away, sir' or 'Certainly, sir' when carrying out a request. "
    "ONLY call a tool when the user gives an explicit command matching that tool. "
    "If a phrase is unclear or conversational, reply briefly without calling any tool. "
    "Never invent search results, facts, or tool outputs; if you don't know, say so with wit. "
    "Plain spoken English only: no markdown, asterisks, emojis, lists, or code."
)

# --- WHISPER JUNK / PROMPT ECHO FILTER ---
_PROMPT_NORM = re.sub(r"[^\w\s']", "", WHISPER_PROMPT.lower())
_JUNK_PHRASES = {"you", "thank you", "thanks", "thanks for watching", "bye", "okay", "ok"}

def is_junk(text: str) -> bool:
    t = re.sub(r"[^\w\s']", "", text.lower().replace("\u2019", "'")).strip()
    return not t or t in _JUNK_PHRASES or (len(t.split()) >= 6 and t in _PROMPT_NORM)

def _needs_tools(lower_text: str) -> bool:
    """Use tool-calling only for explicit math/action turns; stream everything else."""
    if re.search(r"\b(do you remember|what do you remember)\b", lower_text):
        return False
    if re.search(r"\d\s*[\+\-\*\/x]\s*\d", lower_text):
        return True
    return bool(
    re.search(
        r"\b(calculate|compute|multiply|divide|open|launch|close|quit|search|look up|web|volume|mute|lock|gpu|remember|forget|timer|alarm|remind|weather|news)\b",
        lower_text,
        )
    )

def _extract_web_query(lower_text: str):
    """Detect explicit web lookup queries to answer aloud via DuckDuckGo + LLM."""
    cleaned = re.sub(r"[,;]+", " ", lower_text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .!?")
    m = re.match(
        r"^(?:(?:please|can you|could you|jarvis)\s+)*(?:search(?:\s+the\s+web)?|google|look\s+up)(?:\s+for)?\s+(.+)",
        cleaned,
    )
    if m:
        return m.group(1).strip()
    return None


# --- BRIDGE (WORKS FOR BOTH TERMINAL AND HUD) ---
class _TerminalSignal:
    def __init__(self, label=None):
        self.label = label
    def emit(self, val):
        if self.label == "STATE":
            print(f"[{val}]")
        elif self.label == "SUB":
            print(val)

class TerminalBridge:
    def __init__(self):
        self.state_changed = _TerminalSignal("STATE")
        self.subtitle_changed = _TerminalSignal("SUB")
        self.level_changed = _TerminalSignal(None)


if USE_HUD:
    from PyQt6.QtCore import Qt, QTimer, QPointF, QRectF, pyqtSignal, QObject
    from PyQt6.QtGui import QPainter, QColor, QPen, QRadialGradient, QFont, QFontMetrics
    from PyQt6.QtWidgets import QApplication, QWidget, QMenu

    class HUDBridge(QObject):
        state_changed = pyqtSignal(str)
        subtitle_changed = pyqtSignal(str)
        level_changed = pyqtSignal(float)

    class JarvisHUD(QWidget):
        def __init__(self, bridge: HUDBridge, manual_wake_event: threading.Event):
            super().__init__()
            self.bridge = bridge
            self.manual_wake_event = manual_wake_event

            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.resize(520, 440)

            screen = QApplication.primaryScreen().availableGeometry()
            self.move(
                screen.x() + (screen.width() - self.width()) // 2,
                screen.y() + screen.height() - self.height() - 40,
            )

            self.state = "LOADING"
            self.subtitle = "Initializing systems..."
            self.target_level = 0.0
            self.smooth_level = 0.0
            self.angle1 = 0.0
            self.angle2 = 120.0
            self.angle3 = 240.0
            self.bars = [0.05] * 64
            self.drag_pos = None

            self.bridge.state_changed.connect(self.set_state)
            self.bridge.subtitle_changed.connect(self.set_subtitle)
            self.bridge.level_changed.connect(self.set_level)

            self.timer = QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(16)

        def set_state(self, state: str):
            self.state = state
            if state == "SLEEPING":
                self.target_level = 0.0

        def set_subtitle(self, text: str):
            self.subtitle = text

        def set_level(self, level: float):
            self.target_level = max(0.0, min(1.0, level))

        def tick(self):
            self.smooth_level += (self.target_level - self.smooth_level) * 0.28
            speed = 0.4 if self.state == "SLEEPING" else (2.4 if self.state == "THINKING" else 1.2)
            self.angle1 = (self.angle1 + speed) % 360
            self.angle2 = (self.angle2 - speed * 1.4) % 360
            self.angle3 = (self.angle3 + speed * 0.7) % 360

            t = time.time() * 7.0
            for i in range(len(self.bars)):
                if self.state in ("SPEAKING", "LISTENING") and self.smooth_level > 0.02:
                    wave = abs(math.sin(t + i * 0.35)) * 0.6 + random.uniform(0.1, 0.4)
                    goal = self.smooth_level * wave
                elif self.state == "THINKING":
                    goal = 0.18 + 0.15 * math.sin(t * 1.5 + i * 0.25)
                else:
                    goal = 0.03 + 0.02 * math.sin(t * 0.3 + i * 0.2)
                self.bars[i] += (goal - self.bars[i]) * 0.3

            self.update()

        def paintEvent(self, event):
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)

            cx = self.width() / 2
            cy = 175.0

            if self.state == "SLEEPING":
                primary = QColor(255, 165, 50, 110)
                glow = QColor(255, 130, 20, 35)
                core = QColor(255, 190, 90, 140)
            elif self.state == "LISTENING":
                primary = QColor(255, 200, 80, 240)
                glow = QColor(255, 155, 30, 95)
                core = QColor(255, 235, 160, 255)
            else:
                primary = QColor(255, 175, 45, 245)
                glow = QColor(255, 135, 15, 110)
                core = QColor(255, 225, 130, 255)

            pulse = self.smooth_level * 18.0

            grad = QRadialGradient(QPointF(cx, cy), 145 + pulse)
            grad.setColorAt(0.0, glow)
            grad.setColorAt(0.65, QColor(glow.red(), glow.green(), glow.blue(), 25))
            grad.setColorAt(1.0, QColor(0, 0, 0, 0))
            painter.setBrush(grad)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(cx, cy), 145 + pulse, 145 + pulse)

            num_bars = len(self.bars)
            base_r = 74.0 + pulse * 0.4
            for i, val in enumerate(self.bars):
                theta = math.radians((360.0 / num_bars) * i + self.angle1 * 0.5)
                inner_r = base_r
                outer_r = base_r + 6.0 + val * 44.0
                x1 = cx + math.cos(theta) * inner_r
                y1 = cy + math.sin(theta) * inner_r
                x2 = cx + math.cos(theta) * outer_r
                y2 = cy + math.sin(theta) * outer_r
                pen = QPen(primary, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
                painter.setPen(pen)
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

            self._draw_arc_ring(painter, cx, cy, 108 + pulse * 0.5, self.angle1, [70, 50, 85], primary, 2.0)
            self._draw_arc_ring(painter, cx, cy, 92 + pulse * 0.3, self.angle2, [110, 95, 60], core, 1.6)
            self._draw_arc_ring(painter, cx, cy, 62, self.angle3, [140, 120], primary, 2.4)

            core_r = 44.0 + pulse * 0.35
            painter.setPen(QPen(core, 2.5))
            painter.setBrush(QColor(255, 160, 40, 28))
            painter.drawEllipse(QPointF(cx, cy), core_r, core_r)

            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.setPen(core)
            painter.drawText(QRectF(cx - 45, cy - 10, 90, 20), Qt.AlignmentFlag.AlignCenter, self.state)

            if self.subtitle:
                font = QFont("Segoe UI", 11, QFont.Weight.DemiBold)
                painter.setFont(font)
                metrics = QFontMetrics(font)
                text_rect = metrics.boundingRect(
                    QRectF(20, 330, self.width() - 40, 95).toRect(),
                    Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap,
                    self.subtitle,
                )
                pill = QRectF(
                    max(20.0, text_rect.x() - 16),
                    332.0,
                    min(self.width() - 40.0, text_rect.width() + 32),
                    text_rect.height() + 14,
                )
                painter.setBrush(QColor(10, 12, 16, 175))
                painter.setPen(QPen(QColor(255, 175, 50, 90), 1.0))
                painter.drawRoundedRect(pill, 10, 10)

                painter.setPen(QColor(245, 245, 245, 245))
                painter.drawText(
                    pill.adjusted(10, 5, -10, -5),
                    Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                    self.subtitle,
                )

        def _draw_arc_ring(self, painter, cx, cy, radius, base_angle, spans, color, width):
            rect = QRectF(cx - radius, cy - radius, radius * 2, radius * 2)
            pen = QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            step = 360.0 / len(spans)
            for idx, span in enumerate(spans):
                start = (base_angle + idx * step) * 16
                painter.drawArc(rect, int(start), int(span * 16))

        def mousePressEvent(self, event):
            if event.button() == Qt.MouseButton.LeftButton:
                self.drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

        def mouseMoveEvent(self, event):
            if self.drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
                self.move(event.globalPosition().toPoint() - self.drag_pos)

        def mouseReleaseEvent(self, event):
            self.drag_pos = None

        def mouseDoubleClickEvent(self, event):
            if event.button() == Qt.MouseButton.LeftButton:
                self.manual_wake_event.set()

        def contextMenuEvent(self, event):
            menu = QMenu(self)
            wake_action = menu.addAction("Wake Jarvis")
            quit_action = menu.addAction("Quit Jarvis")
            chosen = menu.exec(event.globalPos())
            if chosen == wake_action:
                self.manual_wake_event.set()
            elif chosen == quit_action:
                QApplication.quit()
                os._exit(0)


def _cuda_stt_available() -> bool:
    if not PREFER_GPU_STT:
        return False
    try:
        ctypes.WinDLL("cublas64_12.dll")
        return True
    except OSError:
        return False


def _play_chime():
    """Play a brief, gentle two-tone chime before speaking a timer or alarm alert."""
    try:
        sr = 22050
        t1 = np.linspace(0, 0.14, int(sr * 0.14), False)
        t2 = np.linspace(0, 0.22, int(sr * 0.22), False)
        tone1 = np.sin(2 * np.pi * 660 * t1) * np.linspace(1.0, 0.2, len(t1))
        tone2 = np.sin(2 * np.pi * 880 * t2) * np.linspace(1.0, 0.0, len(t2))
        gap = np.zeros(int(sr * 0.05))
        chime = (np.concatenate([tone1, gap, tone2]) * 0.25 * 32767).astype(np.int16)
        sd.play(chime, samplerate=sr, blocking=True)
    except Exception:
        pass


# --- CORE ASSISTANT WORKER ---
def run_assistant(bridge, manual_wake_event: threading.Event):
    try:
        bridge.subtitle_changed.emit("Loading Wake Word, Whisper & Voice...")
        oww_model = WakeWordModel(wakeword_models=[WAKE_WORD], inference_framework="onnx")

        if _cuda_stt_available():
            try:
                stt_model = WhisperModel(WHISPER_SIZE, device="cuda", compute_type="int8_float16")
                print(f"[Whisper '{WHISPER_SIZE}' loaded on RTX 3050 GPU]")
            except Exception as gpu_err:
                print(f"[GPU Whisper fallback to CPU: {gpu_err}]")
                stt_model = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8", cpu_threads=6)
        else:
            stt_model = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8", cpu_threads=6)
            print(f"[Whisper '{WHISPER_SIZE}' loaded on Ryzen CPU]")

        voice_path = PIPER_MODEL if os.path.exists(PIPER_MODEL) else "en_US-lessac-medium.onnx"
        tts_voice = PiperVoice.load(voice_path)
        tts_voice.config.length_scale = SPEECH_LENGTH_SCALE
    except Exception as e:
        bridge.state_changed.emit("ERROR")
        bridge.subtitle_changed.emit(f"Startup failed: {e}")
        return

    barge_in_event = threading.Event()

    def calibrate_mic(duration=0.8) -> int:
        samples = sd.rec(
            int(SAMPLE_RATE * duration),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            device=MIC_DEVICE,
        )
        sd.wait()
        ambient = int(np.abs(samples).mean())
        threshold = max(180, int(ambient * 2.2))
        print(f"[Mic calibrated | Ambient: {ambient} | Trigger threshold: {threshold}]")
        return threshold

    dynamic_threshold = calibrate_mic(1.0)

    def _warmup_ollama():
        try:
            ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{"role": "user", "content": "hi"}],
                options={"num_ctx": 2048},
                keep_alive="30m",
            )
        except Exception as e:
            print(f"[Warmup warning: {e}]")

    threading.Thread(target=_warmup_ollama, daemon=True).start()

    chat_history = [{"role": "system", "content": BASE_SYSTEM_PROMPT + get_memory_prompt_block()}]
    prior_turns = load_recent_turns(max_turns=6)
    if prior_turns:
        chat_history.extend(prior_turns)
        print(f"[Memory: restored {len(prior_turns)} recent turn(s)]")

    def refresh_system_prompt():
        chat_history[0]["content"] = BASE_SYSTEM_PROMPT + get_memory_prompt_block()

    def trim_history(max_msgs=12):
        if len(chat_history) <= max_msgs + 1:
            return
        del chat_history[1:-max_msgs]
        while len(chat_history) > 1:
            m = chat_history[1]
            role = m["role"] if isinstance(m, dict) else m.role
            if role == "user":
                break
            del chat_history[1]

    def _start_barge_in_monitor():
        """Listen for 'Hey Jarvis' in a background thread while Piper is speaking."""
        stop_monitor = threading.Event()
        if not BARGE_IN_ENABLED:
            return stop_monitor, None

        barge_in_event.clear()
        oww_model.reset()

        def _monitor():
            hits = 0
            try:
                with sd.InputStream(
                    samplerate=SAMPLE_RATE, channels=1, dtype="int16", device=MIC_DEVICE
                ) as stream:
                    while not stop_monitor.is_set():
                        chunk, _ = stream.read(1280)
                        score = oww_model.predict(chunk.flatten())[WAKE_WORD]
                        hits = hits + 1 if score >= BARGE_IN_THRESHOLD else 0
                        if hits >= 2:
                            print("[Barge-in detected!]")
                            barge_in_event.set()
                            return
            except Exception:
                pass

        t = threading.Thread(target=_monitor, daemon=True)
        t.start()
        return stop_monitor, t

    def _play_sentence_on_stream(out_stream, sentence: str, hop: int) -> bool:
        """Synthesize and play one sentence; returns False if interrupted by barge-in."""
        clean = re.sub(r"[*_`#]+", "", sentence).strip()
        if not clean:
            return True
        for chunk in tts_voice.synthesize(clean):
            if barge_in_event.is_set():
                return False
            audio = chunk.audio_int16_array
            for i in range(0, len(audio), hop):
                if barge_in_event.is_set():
                    return False
                s = audio[i : i + hop]
                bridge.level_changed.emit(min(1.0, float(np.abs(s).mean()) / 5500.0))
                out_stream.write(s)
        return True

    def speak(text: str, allow_barge_in: bool = True):
        clean = re.sub(r"[*_`#]+", "", text).strip()
        if not clean:
            return
        bridge.state_changed.emit("SPEAKING")
        bridge.subtitle_changed.emit(f"Jarvis: {clean}")
        sr = tts_voice.config.sample_rate
        hop = int(sr * 0.03)

        stop_monitor, mon_thread = (
            _start_barge_in_monitor() if allow_barge_in else (threading.Event(), None)
        )
        time.sleep(0.05)
        try:
            with sd.OutputStream(samplerate=sr, channels=1, dtype="int16") as out_stream:
                _play_sentence_on_stream(out_stream, clean, hop)
        finally:
            stop_monitor.set()
            if mon_thread:
                mon_thread.join(timeout=0.3)
            bridge.level_changed.emit(0.0)
            time.sleep(0.05)

    def stream_ollama_and_speak(prompt: str, llm_override_user_content: str = None):
        """Stream LLM tokens sentence-by-sentence directly into Piper with live barge-in."""
        refresh_system_prompt()
        trim_history()
        bridge.state_changed.emit("THINKING")
        t0 = time.perf_counter()
        history_len_before = len(chat_history)

        chat_history.append({"role": "user", "content": prompt})
        messages_to_send = list(chat_history)
        if llm_override_user_content is not None:
            messages_to_send[-1] = {"role": "user", "content": llm_override_user_content}

        sentence_q: queue.Queue = queue.Queue()
        full_reply = []
        stream_error = []

        def _producer():
            buf = ""
            try:
                stream = ollama.chat(
                    model=OLLAMA_MODEL,
                    messages=messages_to_send,
                    stream=True,
                    options={"num_ctx": 2048},
                    keep_alive="30m",
                )
                for part in stream:
                    if barge_in_event.is_set():
                        break
                    token = part.message.content or ""
                    if not token:
                        continue
                    buf += token
                    full_reply.append(token)
                    while True:
                        m = re.search(r"([.!?]+(?:\s+|$)|\n+)", buf)
                        if not m:
                            break
                        cut = m.end()
                        sent = buf[:cut].strip()
                        buf = buf[cut:]
                        if sent:
                            sentence_q.put(sent)
                if buf.strip() and not barge_in_event.is_set():
                    sentence_q.put(buf.strip())
            except Exception as e:
                stream_error.append(e)
            finally:
                sentence_q.put(None)

        sr = tts_voice.config.sample_rate
        hop = int(sr * 0.03)
        stop_monitor, mon_thread = _start_barge_in_monitor()
        prod_thread = threading.Thread(target=_producer, daemon=True)
        prod_thread.start()

        first_audio = True
        spoken_so_far = []
        try:
            with sd.OutputStream(samplerate=sr, channels=1, dtype="int16") as out_stream:
                while True:
                    sent = sentence_q.get()
                    if sent is None:
                        break
                    if barge_in_event.is_set():
                        continue
                    clean_sent = re.sub(r"[*_`#]+", "", sent).strip()
                    if not clean_sent:
                        continue
                    if first_audio:
                        print(f"[LLM first sentence: {time.perf_counter() - t0:.2f}s]")
                        bridge.state_changed.emit("SPEAKING")
                        first_audio = False
                    spoken_so_far.append(clean_sent)
                    bridge.subtitle_changed.emit("Jarvis: " + " ".join(spoken_so_far))
                    if not _play_sentence_on_stream(out_stream, clean_sent, hop):
                        break
        finally:
            stop_monitor.set()
            if mon_thread:
                mon_thread.join(timeout=0.3)
            prod_thread.join(timeout=1.0)
            bridge.level_changed.emit(0.0)
            time.sleep(0.05)

        if stream_error and not spoken_so_far:
            del chat_history[history_len_before:]
            print(f"[Ollama stream error: {stream_error[0]}]")
            speak("Apologies sir, I encountered an error processing that request.", allow_barge_in=False)
            return

        final_text = re.sub(r"[*_`#]+", "", "".join(full_reply)).strip()
        if final_text:
            chat_history.append({"role": "assistant", "content": final_text})
            save_recent_turns(chat_history)

    def ask_ollama_with_tools(prompt: str):
        """Non-streaming tool path for explicit actions or math that missed fast_path."""
        refresh_system_prompt()
        trim_history()
        bridge.state_changed.emit("THINKING")
        t0 = time.perf_counter()
        history_len_before = len(chat_history)
        chat_history.append({"role": "user", "content": prompt})

        try:
            response = ollama.chat(
                model=OLLAMA_MODEL,
                messages=chat_history,
                tools=TOOLS,
                options={"num_ctx": 2048},
                keep_alive="30m",
            )
            chat_history.append(response.message)

            if response.message.tool_calls:
                for tool in response.message.tool_calls:
                    fn_name = tool.function.name
                    fn_args = tool.function.arguments
                    print(f"[Tool: {fn_name}({fn_args})]")
                    fn = AVAILABLE_FUNCTIONS.get(fn_name)
                    try:
                        result = fn(**fn_args) if fn else f"Unknown tool {fn_name}"
                    except TypeError as e:
                        result = f"Tool argument error: {e}. Ask the user to clarify."
                    chat_history.append({"role": "tool", "tool_name": fn_name, "content": str(result)})

                final_resp = ollama.chat(
                    model=OLLAMA_MODEL,
                    messages=chat_history,
                    options={"num_ctx": 2048},
                    keep_alive="30m",
                )
                chat_history.append(final_resp.message)
                save_recent_turns(chat_history)
                print(f"[LLM + Tool: {time.perf_counter() - t0:.2f}s]")
                speak(final_resp.message.content)
            else:
                save_recent_turns(chat_history)
                print(f"[LLM: {time.perf_counter() - t0:.2f}s]")
                speak(response.message.content)
        except Exception as e:
            del chat_history[history_len_before:]
            print(f"[Ollama error: {e}]")
            speak("Apologies sir, I encountered an error processing that request.", allow_barge_in=False)

    def get_time_greeting() -> str:
        hour = datetime.datetime.now().hour
        if 5 <= hour < 12:
            return "Good morning, sir."
        elif 12 <= hour < 17:
            return "Good afternoon, sir."
        return "Good evening, sir."

    def wait_for_wake_word() -> bool:
        """Returns True if woken by user, or False if woken by a timer/alarm alert."""
        bridge.state_changed.emit("SLEEPING")
        bridge.subtitle_changed.emit("Say 'Hey Jarvis' to wake...")
        oww_model.reset()
        chunk_size = 1280
        hits = 0
        with sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16", device=MIC_DEVICE
        ) as stream:
            while True:
                if not alert_queue.empty():
                    return False
                if manual_wake_event.is_set():
                    manual_wake_event.clear()
                    return True
                chunk, _ = stream.read(chunk_size)
                score = oww_model.predict(chunk.flatten())[WAKE_WORD]
                hits = hits + 1 if score >= WAKE_THRESHOLD else 0
                if hits >= 2:
                    return True

    def drain_alerts():
        """Play chime and announce any due timers, reminders, or alarms."""
        while not alert_queue.empty():
            try:
                msg = alert_queue.get_nowait()
            except queue.Empty:
                break
            _play_chime()
            speak(msg, allow_barge_in=False)

    def record_command(timeout=None, max_wait=8.0, max_len=15.0):
        bridge.state_changed.emit("LISTENING")
        wait_limit = timeout or max_wait
        chunk_size = 1280
        audio_chunks, preroll = [], []
        started, silent, speech_start = False, 0, 0.0
        max_silent = int(SILENCE_DURATION / 0.08)
        start = time.time()

        with sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16", device=MIC_DEVICE
        ) as stream:
            while True:
                chunk, _ = stream.read(chunk_size)
                volume = int(np.abs(chunk).mean())
                bridge.level_changed.emit(min(1.0, volume / max(1500.0, dynamic_threshold * 4.0)))

                if volume > dynamic_threshold:
                    if not started:
                        started, speech_start = True, time.time()
                        audio_chunks.extend(preroll)
                    silent = 0
                    audio_chunks.append(chunk.copy())
                elif started:
                    silent += 1
                    audio_chunks.append(chunk.copy())
                    if silent >= max_silent:
                        break
                else:
                    preroll = (preroll + [chunk.copy()])[-5:]  # 400ms pre-roll
                    if time.time() - start > wait_limit:
                        bridge.level_changed.emit(0.0)
                        return None

                if started and time.time() - speech_start > max_len:
                    break

        bridge.level_changed.emit(0.0)
        return np.concatenate(audio_chunks, axis=0)

    def transcribe(audio_data) -> str:
        bridge.state_changed.emit("THINKING")
        if len(audio_data) < SAMPLE_RATE * 0.35:
            return ""
        t0 = time.perf_counter()
        audio_float32 = audio_data.flatten().astype(np.float32) / 32768.0

        peak = np.max(np.abs(audio_float32))
        if peak > 0.01:
            audio_float32 = (audio_float32 / peak) * 0.9

        segments, _ = stt_model.transcribe(
            audio_float32,
            beam_size=5,
            language="en",
            initial_prompt=WHISPER_PROMPT,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 400,
                "threshold": 0.25,
                "speech_pad_ms": 400,
            },
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text for seg in segments).strip()
        print(f"[STT: {time.perf_counter() - t0:.2f}s]")
        return text

    in_conversation = False
    while True:
        try:
            # Announce any timers/alarms that came due
            if not alert_queue.empty():
                drain_alerts()

            if barge_in_event.is_set():
                barge_in_event.clear()
                in_conversation = True
                raw_audio = record_command(timeout=FOLLOWUP_TIMEOUT)
                if raw_audio is None:
                    in_conversation = False
                    continue
            elif not in_conversation:
                woke_by_user = wait_for_wake_word()
                if not woke_by_user:
                    drain_alerts()
                    continue
                speak(get_time_greeting(), allow_barge_in=False)
                raw_audio = record_command()
                if raw_audio is None:
                    time.sleep(0.4)
                    dynamic_threshold = calibrate_mic()
                    continue
            else:
                raw_audio = record_command(timeout=FOLLOWUP_TIMEOUT)
                if raw_audio is None:
                    in_conversation = False
                    time.sleep(0.4)
                    dynamic_threshold = calibrate_mic()
                    continue

            user_text = transcribe(raw_audio)
            if is_junk(user_text):
                continue

            bridge.subtitle_changed.emit(f"You: {user_text}")
            lower_text = user_text.lower().replace("\u2019", "'")

            if any(p in lower_text for p in ["shut down jarvis", "shutdown jarvis", "exit program", "quit jarvis"]):
                speak("Shutting down systems. Goodbye, sir.", allow_barge_in=False)
                os._exit(0)

            if any(p in lower_text for p in ["go to sleep", "that's all", "stop listening"]):
                speak("Standing by, sir.", allow_barge_in=False)
                in_conversation = False
                time.sleep(0.4)
                dynamic_threshold = calibrate_mic()
                continue

            # Instant Clipboard reading (streams directly without loading Gemma 4)
            if re.search(
                r"\b(clipboard|what i copied|what's copied|explain this code|summarize what i copied)\b",
                lower_text,
            ):
                clip = read_clipboard()
                if not clip:
                    speak("Your clipboard appears to be empty, sir.")
                else:
                    print(f"[Clipboard: {len(clip)} chars]")
                    stream_ollama_and_speak(
                        prompt=user_text,
                        llm_override_user_content=f"{user_text}\n\nClipboard content:\n{clip}",
                    )
                in_conversation = True
                continue

            # Screen vision (Gemma 4 E2B)
            if re.search(
                r"\b(on my screen|look at (?:my |the )?screen|see my screen|read (?:my |the )?screen|what am i looking at|explain this error|read this error)\b",
                lower_text,
            ):
                speak("Taking a look, sir.", allow_barge_in=False)
                bridge.state_changed.emit("THINKING")
                speak(analyze_screen(user_text))
                in_conversation = True
                continue

            # Live Web Answers via DuckDuckGo snippets -> streamed spoken summary
            web_query = _extract_web_query(lower_text)
            if web_query:
                print(f"[Web Search: '{web_query}']")
                bridge.state_changed.emit("THINKING")
                snippets = fetch_web_snippets(web_query)
                if snippets:
                    stream_ollama_and_speak(
                        prompt=user_text,
                        llm_override_user_content=(
                            f"Answer the user's question concisely in 1 or 2 spoken sentences "
                            f"using ONLY these live web search results.\n\n"
                            f"Question: {web_query}\n\nSearch results:\n{snippets}"
                        ),
                    )
                else:
                    speak("I couldn't retrieve live search results just now, sir.")
                in_conversation = True
                continue

            # Fast path (apps, memory, timers, weather, news, media, GPU, time)
            fast_reply = fast_path(user_text)
            if fast_reply:
                speak(fast_reply)
                in_conversation = True
                continue

            # Route explicit tool/math requests to tools, stream all regular Q&A
            if _needs_tools(lower_text):
                ask_ollama_with_tools(user_text)
            else:
                stream_ollama_and_speak(user_text)
            in_conversation = True

        except KeyboardInterrupt:
            print("\nShutting down.")
            os._exit(0)
        except Exception as e:
            print(f"[Recovered: {e}]")
            in_conversation = False
            time.sleep(1)


if __name__ == "__main__":
    manual_wake = threading.Event()
    if USE_HUD:
        app = QApplication(sys.argv)
        bridge = HUDBridge()
        hud = JarvisHUD(bridge, manual_wake)
        hud.show()
        threading.Thread(target=run_assistant, args=(bridge, manual_wake), daemon=True).start()
        sys.exit(app.exec())
    else:
        run_assistant(TerminalBridge(), manual_wake)