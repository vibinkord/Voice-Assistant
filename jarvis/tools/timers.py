"""SQLite-persisted timers, reminders, and alarms."""

from __future__ import annotations

import datetime as dt
import logging
import queue
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from jarvis.core.config import CONFIG
from jarvis.tools.registry import tool

logger = logging.getLogger(__name__)
alert_queue: queue.Queue[str] = queue.Queue()


def parse_duration_seconds(text: str) -> int:
    total = 0
    pattern = re.compile(r"(\d+)\s*(hours?|hrs?|minutes?|mins?|seconds?|secs?)\b", re.I)
    for amount, unit in pattern.findall(text):
        key = unit.lower()
        multiplier = 3600 if key.startswith(("h",)) else 60 if key.startswith("m") else 1
        total += int(amount) * multiplier
    return total


def format_duration(seconds: int) -> str:
    hours, remainder = divmod(max(0, seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if minutes:
        parts.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
    if secs:
        parts.append(f"{secs} second{'s' if secs != 1 else ''}")
    return " and ".join(parts) or "0 seconds"


class TimerManager:
    def __init__(
        self,
        database_path: Path = CONFIG.database_path,
        notifications: queue.Queue[str] | None = None,
        shutdown_event: threading.Event | None = None,
    ) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.notifications = notifications or queue.Queue()
        self.shutdown_event = shutdown_event or threading.Event()
        self._lock = threading.RLock()
        self._timers: dict[str, threading.Timer] = {}
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS alerts "
                "(id TEXT PRIMARY KEY, label TEXT NOT NULL, message TEXT NOT NULL, fire_at REAL NOT NULL)"
            )
        self.reload()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database_path, timeout=10)

    def add(self, seconds: int, label: str, message: str) -> str:
        if seconds <= 0:
            raise ValueError("Timer duration must be positive.")
        alert_id = uuid.uuid4().hex
        fire_at = time.time() + seconds
        with self._connect() as db:
            db.execute(
                "INSERT INTO alerts(id, label, message, fire_at) VALUES (?, ?, ?, ?)",
                (alert_id, label, message, fire_at),
            )
        self._schedule(alert_id, fire_at, message)
        return alert_id

    def _schedule(self, alert_id: str, fire_at: float, message: str) -> None:
        delay = max(0.0, fire_at - time.time())

        def fire() -> None:
            if self.shutdown_event.is_set():
                return
            with self._lock:
                self._timers.pop(alert_id, None)
            with self._connect() as db:
                db.execute("DELETE FROM alerts WHERE id = ?", (alert_id,))
            self.notifications.put(message)

        timer = threading.Timer(delay, fire)
        timer.daemon = True
        with self._lock:
            self._timers[alert_id] = timer
        timer.start()

    def reload(self) -> None:
        with self._connect() as db:
            rows = db.execute("SELECT id, message, fire_at FROM alerts ORDER BY fire_at").fetchall()
        for alert_id, message, fire_at in rows:
            self._schedule(alert_id, float(fire_at), message)

    def list(self) -> str:
        with self._connect() as db:
            rows = db.execute("SELECT label, fire_at FROM alerts ORDER BY fire_at").fetchall()
        if not rows:
            return "You have no active timers or alarms, sir."
        now = time.time()
        active = [f"{label} with {format_duration(int(fire_at - now))} remaining" for label, fire_at in rows]
        return "Active alerts, sir: " + "; ".join(active) + "."

    def cancel_all(self) -> str:
        with self._lock:
            count = len(self._timers)
            for timer in self._timers.values():
                timer.cancel()
            self._timers.clear()
        with self._connect() as db:
            db.execute("DELETE FROM alerts")
        return f"Cancelled {count} active timer{'s' if count != 1 else ''}, sir."

    def shutdown(self) -> None:
        with self._lock:
            for timer in self._timers.values():
                timer.cancel()
            self._timers.clear()


_manager: TimerManager | None = None


def configure_timer_manager(manager: TimerManager) -> None:
    global _manager
    if _manager is not None:
        _manager.shutdown()
    _manager = manager


def _get_manager() -> TimerManager:
    global _manager
    if _manager is None:
        _manager = TimerManager(notifications=alert_queue)
    return _manager


@tool(risk="safe")
def set_timer(duration: str, label: str = "") -> str:
    """Set a countdown timer or reminder.

    Args:
        duration: Duration, such as 5 minutes or 30 seconds
        label: Optional reminder note
    """
    seconds = parse_duration_seconds(duration)
    if seconds <= 0:
        return "Please specify a valid timer duration, sir."
    clean_label = label.strip(" .!?")
    spoken = format_duration(seconds)
    if clean_label:
        message = f"Sir, your {spoken} reminder is up: {clean_label}."
        _get_manager().add(seconds, clean_label, message)
        return f"Reminder set for {spoken} to {clean_label}, sir."
    message = f"Sir, your {spoken} timer is complete."
    _get_manager().add(seconds, f"{spoken} timer", message)
    return f"Timer set for {spoken}, sir."


@tool(risk="safe")
def set_alarm(alarm_time: str, label: str = "") -> str:
    """Set an alarm for a specific local clock time.

    Args:
        alarm_time: Time such as 7:30 AM or 9 PM
        label: Optional alarm label
    """
    match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", alarm_time.lower().replace(".", ""))
    if not match:
        return "Please provide a clock time with AM or PM, sir."
    hour, minute, meridiem = int(match.group(1)), int(match.group(2) or 0), match.group(3)
    if hour < 1 or hour > 12 or minute > 59:
        return "That does not appear to be a valid clock time, sir."
    hour = hour % 12 + (12 if meridiem == "pm" else 0)
    now = dt.datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += dt.timedelta(days=1)
    seconds = int((target - now).total_seconds())
    display = target.strftime("%I:%M %p").lstrip("0")
    clean_label = label.strip(" .!?")
    message = f"Sir, your {display} alarm is ringing{': ' + clean_label if clean_label else ''}."
    _get_manager().add(seconds, f"{display} alarm", message)
    return f"Alarm set for {display}, sir."


@tool(risk="safe")
def list_timers() -> str:
    """List active timers, reminders, and alarms."""
    return _get_manager().list()


@tool(risk="safe")
def cancel_timers() -> str:
    """Cancel every active timer and alarm."""
    return _get_manager().cancel_all()
