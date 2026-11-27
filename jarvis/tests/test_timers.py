import queue
import threading

from jarvis.tools.timers import TimerManager, format_duration, parse_duration_seconds
from jarvis.core.memory import MemoryStore


def test_duration_parsing_and_formatting() -> None:
    assert parse_duration_seconds("1 hour 15 minutes 5 seconds") == 4505
    assert format_duration(3661) == "1 hour and 1 minute and 1 second"
    assert parse_duration_seconds("nonsense") == 0


def test_timer_persists_and_reloads(tmp_path) -> None:
    database = tmp_path / "memory.db"
    first = TimerManager(database, queue.Queue(), threading.Event())
    first.add(3600, "test reminder", "time to test")
    first.shutdown()
    notifications: queue.Queue[str] = queue.Queue()
    reloaded = TimerManager(database, notifications, threading.Event())
    assert "test reminder" in reloaded.list()
    assert "Cancelled 1" in reloaded.cancel_all()
    reloaded.shutdown()


def test_memory_and_timers_share_database_without_schema_conflict(tmp_path) -> None:
    database = tmp_path / "memory.db"
    MemoryStore(database)
    manager = TimerManager(database, queue.Queue(), threading.Event())
    manager.add(3600, "shared-db", "shared database test")
    assert "shared-db" in manager.list()
    manager.cancel_all()
    manager.shutdown()
