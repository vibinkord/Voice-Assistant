"""Voice and text entry points for Jarvis."""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import queue
import re
import threading
from collections.abc import Callable

from jarvis.core.audio import AudioService
from jarvis.core.brain import AgentBrain, fast_path
from jarvis.core.config import CONFIG
from jarvis.core.logger import configure_logging
from jarvis.core.memory import MemoryStore
from jarvis.core.stt import SpeechRecognizer
from jarvis.core.tts import SpeechSynthesizer
from jarvis.tools.timers import TimerManager, alert_queue, configure_timer_manager
from jarvis.ui.hud import TerminalBridge

logger = logging.getLogger(__name__)
_JUNK = {"you", "thank you", "thanks", "thanks for watching", "bye", "okay", "ok"}


def _is_junk(text: str) -> bool:
    normalized = re.sub(r"[^\w\s']", "", text.lower()).strip()
    return not normalized or normalized in _JUNK


def _time_greeting() -> str:
    hour = dt.datetime.now().hour
    if 5 <= hour < 12:
        return "Good morning, sir."
    if hour < 17:
        return "Good afternoon, sir."
    return "Good evening, sir."


def _confirmation(
    text_mode: bool,
    tts: SpeechSynthesizer | None,
    audio: AudioService | None,
    stt: SpeechRecognizer | None,
    shutdown_event: threading.Event,
) -> Callable[[str], bool]:
    def confirm(tool_name: str) -> bool:
        if text_mode:
            try:
                answer = input(f"Confirm {tool_name}? [y/N] ").strip().lower()
            except EOFError:
                return False
            return answer in {"y", "yes"}
        if tts is None or audio is None or stt is None:
            return False
        tts.speak("Shall I proceed, sir?", allow_barge_in=False)
        captured = audio.record_command(timeout=4.0, max_wait=4.0, max_len=5.0)
        if captured is None or shutdown_event.is_set():
            return False
        answer = stt.transcribe(captured).lower().strip()
        return bool(re.search(r"\b(yes|yeah|yep|proceed|do it|please do)\b", answer)) and not bool(
            re.search(r"\b(no|don't|do not|cancel)\b", answer)
        )
    return confirm


def _handle_alerts(tts: SpeechSynthesizer) -> None:
    while True:
        try:
            message = alert_queue.get_nowait()
        except queue.Empty:
            return
        tts.play_chime()
        tts.speak(message, allow_barge_in=False)


def run_voice(
    bridge: object | None = None,
    manual_wake_event: threading.Event | None = None,
    shutdown_event: threading.Event | None = None,
) -> None:
    shutdown = shutdown_event or threading.Event()
    manual_wake = manual_wake_event or threading.Event()
    timer_manager = TimerManager(CONFIG.database_path, alert_queue, shutdown)
    configure_timer_manager(timer_manager)
    memory = MemoryStore(CONFIG.database_path, CONFIG.embedding_model)
    brain = AgentBrain(memory=memory)
    try:
        audio = AudioService(shutdown, bridge=bridge)
        stt = SpeechRecognizer()
        tts = SpeechSynthesizer(audio)
    except Exception:
        logger.exception("Voice services failed to initialize")
        if bridge:
            bridge.state_changed.emit("ERROR")
            bridge.subtitle_changed.emit("Voice startup failed; see the log.")
        timer_manager.shutdown()
        return

    confirm = _confirmation(False, tts, audio, stt, shutdown)
    in_conversation = False
    try:
        audio.calibrate(force=True)
        while not shutdown.is_set():
            if not alert_queue.empty():
                _handle_alerts(tts)

            if tts.barge_event.is_set():
                tts.barge_event.clear()
                captured = audio.record_command(timeout=CONFIG.followup_timeout)
                in_conversation = captured is not None
            elif in_conversation:
                captured = audio.record_command(timeout=CONFIG.followup_timeout)
                if captured is None:
                    in_conversation = False
                    continue
            else:
                woke = audio.wait_for_wake(manual_wake, alert_queue)
                if shutdown.is_set():
                    break
                if not woke:
                    _handle_alerts(tts)
                    continue
                tts.speak(_time_greeting(), allow_barge_in=False)
                captured = audio.record_command()

            if captured is None:
                continue
            prompt = stt.transcribe(captured)
            if _is_junk(prompt):
                continue
            logger.info("User said: %s", prompt)
            if bridge:
                bridge.subtitle_changed.emit(f"You: {prompt}")

            direct = fast_path(prompt)
            if direct == "__shutdown__":
                tts.speak("Shutting down systems. Goodbye, sir.", allow_barge_in=False)
                shutdown.set()
                break
            if direct == "__sleep__":
                tts.speak("Standing by, sir.", allow_barge_in=False)
                in_conversation = False
                continue
            if direct is not None:
                print(direct)
                tts.speak(direct)
                in_conversation = True
                continue

            if bridge:
                bridge.state_changed.emit("THINKING")
            result = brain.process(prompt, confirm)
            for name, output in result.tool_results:
                print(f"\n[Tool: {name}]\n{output}\n")
            print(f"\nJarvis: {result.display_text}\n")
            if bridge:
                bridge.subtitle_changed.emit("Jarvis: " + result.spoken_text)
            tts.speak(result.spoken_text)
            in_conversation = True
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
        shutdown.set()
    except Exception:
        logger.exception("Voice loop stopped after an unexpected error")
    finally:
        shutdown.set()
        timer_manager.shutdown()
        memory.close()


def run_text(prompt: str | None = None) -> None:
    shutdown = threading.Event()
    timer_manager = TimerManager(CONFIG.database_path, alert_queue, shutdown)
    configure_timer_manager(timer_manager)
    brain = AgentBrain()
    confirm = _confirmation(True, None, None, None, shutdown)
    try:
        if prompt is not None:
            prompts = [prompt]
        else:
            print("Jarvis text mode. Type 'exit' to quit.")
            prompts = None
        while True:
            if prompts is not None:
                if not prompts:
                    break
                current = prompts.pop(0)
            else:
                current = input("You: ")
            if current.lower().strip() in {"exit", "quit"}:
                break
            if not current.strip():
                continue
            direct = fast_path(current)
            if direct == "__shutdown__":
                print("Shutting down, sir.")
                break
            if direct == "__sleep__":
                print("Text mode has no listening state.")
                continue
            if direct is not None:
                print(direct)
                continue
            result = brain.process(current, confirm)
            for name, output in result.tool_results:
                print(f"\n[Tool: {name}]\n{output}")
            print(f"\nJarvis: {result.display_text}\n")
    except (KeyboardInterrupt, EOFError):
        print("\nExiting text mode.")
    finally:
        shutdown.set()
        timer_manager.shutdown()
        brain.memory.close()


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="J.A.R.V.I.S. personal assistant")
    parser.add_argument("--text", nargs="?", const="", metavar="PROMPT", help="Run in text mode")
    parser.add_argument("--hud", action="store_true", help="Show the PyQt6 HUD in voice mode")
    args = parser.parse_args()
    if args.text is not None:
        run_text(args.text if args.text else None)
        return
    if args.hud:
        from PyQt6.QtWidgets import QApplication

        from jarvis.ui.hud import HUDBridge, JarvisHUD

        app = QApplication([])
        bridge = HUDBridge()
        manual_wake = threading.Event()
        shutdown = threading.Event()
        hud = JarvisHUD(bridge, manual_wake, shutdown)
        hud.show()
        worker = threading.Thread(
            target=run_voice,
            args=(bridge, manual_wake, shutdown),
            name="jarvis-voice",
            daemon=True,
        )
        worker.start()
        app.exec()
        shutdown.set()
        worker.join(timeout=3)
        return
    run_voice(TerminalBridge())


if __name__ == "__main__":
    main()
