import io
import os
import re
import json
import time
import queue
import ctypes
import datetime
import threading
import subprocess
import webbrowser
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import mss
import ollama
from PIL import Image

try:
    import pyperclip
except ImportError:
    pyperclip = None

try:
    import requests
except ImportError:
    requests = None

try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

# --- SHARED CONFIG ---
OLLAMA_MODEL = "llama3.2:3b"
VISION_MODEL = "gemma4:e2b"
DEFAULT_WEATHER_CITY = ""  # Leave blank for auto-location via IP, or set e.g. "Coonoor"
MEMORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jarvis_memory.json")

# Thread-safe queue for firing timers, reminders, and alarms without colliding with audio streams
alert_queue: queue.Queue = queue.Queue()
_active_timers: list = []
_timers_lock = threading.Lock()


# --- PERSISTENT MEMORY (JSON) ---
def _load_memory_data() -> dict:
    if not os.path.exists(MEMORY_FILE):
        return {"facts": [], "recent_turns": []}
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "facts": list(data.get("facts", [])),
            "recent_turns": list(data.get("recent_turns", [])),
        }
    except Exception:
        return {"facts": [], "recent_turns": []}

def _save_memory_data(data: dict):
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[Memory save error: {e}]")

def remember_fact(fact: str = "") -> str:
    """Save a personal fact, note, or preference to persistent memory across restarts.

    Args:
        fact: The fact or note to remember
    """
    clean = fact.strip(" .!?,")
    if not clean:
        return "You didn't tell me what to remember, sir."
    data = _load_memory_data()
    if not any(f.lower() == clean.lower() for f in data["facts"]):
        data["facts"].append(clean)
        data["facts"] = data["facts"][-50:]
        _save_memory_data(data)
    return f"Noted, sir. I'll remember that {clean}."

def forget_fact(keyword: str = "") -> str:
    """Remove saved facts matching a keyword from persistent memory.

    Args:
        keyword: A word or phrase identifying the memory to remove
    """
    kw = keyword.lower().strip(" .!?,")
    if not kw:
        return "Tell me what you'd like me to forget, sir."
    data = _load_memory_data()
    before = len(data["facts"])
    data["facts"] = [f for f in data["facts"] if kw not in f.lower()]
    removed = before - len(data["facts"])
    if removed:
        _save_memory_data(data)
        return f"Done, sir. I cleared {removed} matching note{'s' if removed != 1 else ''}."
    return f"I couldn't find anything saved about {keyword}, sir."

def list_memories() -> str:
    """List saved notes and facts from persistent memory."""
    facts = _load_memory_data()["facts"]
    if not facts:
        return "My memory bank is currently empty, sir."
    return "Here is what I have noted, sir: " + "; ".join(facts[-5:]) + "."

def get_memory_prompt_block() -> str:
    facts = _load_memory_data()["facts"]
    if not facts:
        return ""
    joined = "; ".join(facts[-20:])
    return f" Saved facts about the user: {joined}."

def load_recent_turns(max_turns: int = 6) -> list:
    turns = _load_memory_data()["recent_turns"]
    return [t for t in turns if isinstance(t, dict) and t.get("role") in ("user", "assistant")][-max_turns:]

def save_recent_turns(chat_history: list, max_turns: int = 6):
    serializable = []
    for m in chat_history[1:]:
        role = m["role"] if isinstance(m, dict) else getattr(m, "role", None)
        content = m.get("content", "") if isinstance(m, dict) else getattr(m, "content", "")
        if role in ("user", "assistant") and content:
            serializable.append({"role": role, "content": str(content)})
    data = _load_memory_data()
    data["recent_turns"] = serializable[-max_turns:]
    _save_memory_data(data)


# --- CLIPBOARD ---
def read_clipboard(max_chars: int = 3000) -> str:
    """Read the current text copied to the Windows clipboard."""
    if pyperclip is None:
        return ""
    try:
        text = (pyperclip.paste() or "").strip()
        return text[:max_chars]
    except Exception:
        return ""


# --- LIVE WEB ANSWERS (DDGS) ---
def fetch_web_snippets(query: str, max_results: int = 4) -> str:
    """Fetch top DuckDuckGo text snippets, falling back to Google News RSS if DDGS returns empty."""
    q = re.sub(r"[^\w\s'-]", " ", query)
    q = re.sub(r"\s+", " ", q).strip()
    if not q:
        return ""

    if DDGS is not None:
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(q, region="in-en", max_results=max_results))
            if results:
                lines = []
                for idx, item in enumerate(results, 1):
                    title = (item.get("title") or "").strip()
                    body = (item.get("body") or item.get("snippet") or "").strip()
                    lines.append(f"{idx}. {title}: {body}")
                return "\n".join(lines)
        except Exception as e:
            print(f"[DDGS fallback to RSS: {e}]")

    # Fallback: Google News RSS search (no rate-limit issues)
    if requests is not None:
        try:
            url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
            r.raise_for_status()
            root = ET.fromstring(r.content)
            items = root.findall(".//item")[:max_results]
            lines = []
            for idx, item in enumerate(items, 1):
                title = re.sub(r"\s+-\s+[^-]+$", "", (item.findtext("title") or "").strip())
                if title:
                    lines.append(f"{idx}. {title}")
            return "\n".join(lines)
        except Exception as e:
            print(f"[RSS fallback error: {e}]")
    return ""

def web_search(query: str = "") -> str:
    """Search the web and return live text snippets to answer a question aloud. Use this instead of open_browser_search unless the user explicitly asks to open a browser tab.

    Args:
        query: The search terms to look up
    """
    snippets = fetch_web_snippets(query)
    return snippets or "No live search results were found."

# --- WEATHER & NEWS ---
def get_weather(city: str = "") -> str:
    """Get current weather conditions for a city (or auto-detected location).

    Args:
        city: Optional city name (leave empty for current location)
    """
    if requests is None:
        return "The requests package is not installed, sir."
    loc = (city or DEFAULT_WEATHER_CITY).strip(" .!?")
    url = f"https://wttr.in/{quote_plus(loc)}?format=j1" if loc else "https://wttr.in/?format=j1"
    try:
        r = requests.get(url, headers={"User-Agent": "curl/8.0"}, timeout=6)
        r.raise_for_status()
        data = r.json()
        cur = data["current_condition"][0]
        area = data.get("nearest_area", [{}])[0]
        place = loc or (area.get("areaName", [{}])[0].get("value") or "your area")
        desc = cur["weatherDesc"][0]["value"]
        temp_c = cur["temp_C"]
        feels_c = cur["FeelsLikeC"]
        humidity = cur["humidity"]
        return (
            f"In {place}, it is currently {temp_c} degrees Celsius and {desc.lower()}, "
            f"feeling like {feels_c} with {humidity} percent humidity, sir."
        )
    except Exception as e:
        print(f"[Weather error: {e}]")
        return "I couldn't reach the weather service just now, sir."

def get_news(topic: str = "") -> str:
    """Fetch top 3 current news headlines via Google News RSS.

    Args:
        topic: Optional topic such as 'tech', 'india', 'world', 'sports', or any keyword
    """
    if requests is None:
        return "The requests package is not installed, sir."
    t = topic.lower().strip(" .!?")
    topic_urls = {
        "tech": "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-IN&gl=IN&ceid=IN:en",
        "technology": "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-IN&gl=IN&ceid=IN:en",
        "world": "https://news.google.com/rss/headlines/section/topic/WORLD?hl=en-IN&gl=IN&ceid=IN:en",
        "business": "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-IN&gl=IN&ceid=IN:en",
        "sports": "https://news.google.com/rss/headlines/section/topic/SPORTS?hl=en-IN&gl=IN&ceid=IN:en",
        "science": "https://news.google.com/rss/headlines/section/topic/SCIENCE?hl=en-IN&gl=IN&ceid=IN:en",
    }
    if not t or t in ("top", "latest", "general", "today", "india"):
        url = "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en"
    elif t in topic_urls:
        url = topic_urls[t]
    else:
        url = f"https://news.google.com/rss/search?q={quote_plus(t)}&hl=en-IN&gl=IN&ceid=IN:en"

    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        items = root.findall(".//item")[:3]
        if not items:
            return "I couldn't find any headlines right now, sir."
        headlines = []
        for item in items:
            title = (item.findtext("title") or "").strip()
            # Strip trailing " - Source Name" for cleaner speech
            title = re.sub(r"\s+-\s+[^-]+$", "", title).strip()
            if title:
                headlines.append(title)
        prefix = f"Top {t} headlines, sir: " if t else "Here are the top headlines, sir: "
        return prefix + ". ".join(headlines) + "."
    except Exception as e:
        print(f"[News error: {e}]")
        return "I couldn't fetch the news right now, sir."


# --- TIMERS, REMINDERS & ALARMS ---
def _format_duration(seconds: int) -> str:
    hrs, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    parts = []
    if hrs:
        parts.append(f"{hrs} hour{'s' if hrs != 1 else ''}")
    if mins:
        parts.append(f"{mins} minute{'s' if mins != 1 else ''}")
    if secs:
        parts.append(f"{secs} second{'s' if secs != 1 else ''}")
    return " and ".join(parts) or "0 seconds"

def _parse_duration_seconds(text: str) -> int:
    total = 0
    for val, unit in re.findall(r"(\d+)\s*(hour|hr|minute|min|second|sec)s?", text.lower()):
        n = int(val)
        if unit.startswith("h"):
            total += n * 3600
        elif unit.startswith("m"):
            total += n * 60
        else:
            total += n
    return total

def _schedule_alert(delay_sec: float, label: str, message: str):
    entry = {"label": label, "fire_at": time.time() + delay_sec, "timer": None}

    def _fire():
        with _timers_lock:
            if entry in _active_timers:
                _active_timers.remove(entry)
        alert_queue.put(message)

    t = threading.Timer(delay_sec, _fire)
    t.daemon = True
    entry["timer"] = t
    with _timers_lock:
        _active_timers.append(entry)
    t.start()

def set_timer(duration: str = "", label: str = "") -> str:
    """Set a countdown timer or reminder.

    Args:
        duration: Duration such as '5 minutes', '30 seconds', or '1 hour 15 minutes'
        label: Optional reminder note (e.g. 'check the oven')
    """
    secs = _parse_duration_seconds(duration)
    if secs <= 0:
        return "Please specify a valid duration for the timer, sir."
    clean_label = label.strip(" .!?")
    spoken_dur = _format_duration(secs)
    if clean_label:
        msg = f"Sir, your {spoken_dur} reminder is up: {clean_label}."
        _schedule_alert(secs, clean_label, msg)
        return f"Reminder set for {spoken_dur} to {clean_label}, sir."
    msg = f"Sir, your {spoken_dur} timer is complete."
    _schedule_alert(secs, f"{spoken_dur} timer", msg)
    return f"Timer set for {spoken_dur}, sir."

def set_alarm(alarm_time: str = "", label: str = "") -> str:
    """Set an alarm ONLY when the user provides a specific clock time (e.g. '7:30 AM', '9 PM'). If no time is given, ask the user instead of calling this tool.

    Args:
        alarm_time: Exact clock time spoken by the user
        label: Optional alarm label
    """
    t = alarm_time.lower().replace(".", "").strip()
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", t)
    if not m:
        return "I couldn't understand that alarm time, sir."
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    ampm = m.group(3)

    if ampm == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0

    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return "That doesn't appear to be a valid clock time, sir."

    now = datetime.datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += datetime.timedelta(days=1)

    delay = (target - now).total_seconds()
    spoken_time = target.strftime("%I:%M %p").lstrip("0")
    clean_label = label.strip(" .!?")
    msg = (
        f"Sir, your {spoken_time} alarm is ringing: {clean_label}."
        if clean_label
        else f"Sir, your {spoken_time} alarm is ringing."
    )
    _schedule_alert(delay, f"{spoken_time} alarm", msg)
    return f"Alarm set for {spoken_time}, sir."

def list_timers() -> str:
    """List currently active timers, reminders, and alarms."""
    with _timers_lock:
        if not _active_timers:
            return "You have no active timers or alarms, sir."
        now = time.time()
        parts = []
        for entry in _active_timers:
            rem = max(0, int(entry["fire_at"] - now))
            parts.append(f"{entry['label']} with {_format_duration(rem)} remaining")
    return "Active alerts, sir: " + "; ".join(parts) + "."

def cancel_timers() -> str:
    """Cancel all active timers, reminders, and alarms."""
    with _timers_lock:
        count = len(_active_timers)
        for entry in _active_timers:
            entry["timer"].cancel()
        _active_timers.clear()
    if count == 0:
        return "There were no active timers to cancel, sir."
    return f"Cancelled {count} active timer{'s' if count != 1 else ''}, sir."


# --- APP MAPS ---
OPEN_APPS = {
    "calculator": lambda: os.startfile("calc.exe"),
    "calc": lambda: os.startfile("calc.exe"),
    "notepad": lambda: os.startfile("notepad.exe"),
    "explorer": lambda: os.startfile("explorer.exe"),
    "files": lambda: os.startfile("explorer.exe"),
    "vscode": lambda: subprocess.Popen("code", shell=True),
    "vs code": lambda: subprocess.Popen("code", shell=True),
    "code": lambda: subprocess.Popen("code", shell=True),
    "brave": lambda: subprocess.Popen("start brave", shell=True),
    "browser": lambda: subprocess.Popen("start brave", shell=True),
    "terminal": lambda: subprocess.Popen("wt", shell=True),
    "spotify": lambda: os.startfile("spotify:"),
}

CLOSE_APPS = {
    "calculator": "CalculatorApp.exe",
    "calc": "CalculatorApp.exe",
    "notepad": "Notepad.exe",
    "brave": "brave.exe",
    "browser": "brave.exe",
    "vscode": "Code.exe",
    "vs code": "Code.exe",
    "code": "Code.exe",
    "spotify": "Spotify.exe",
    "terminal": "WindowsTerminal.exe",
}

_MEDIA_KEYS = {
    "volume up": 0xAF,
    "volume down": 0xAE,
    "mute": 0xAD,
    "play pause": 0xB3,
    "next track": 0xB0,
    "previous track": 0xB1,
}

def _match_app(name: str, mapping: dict):
    cleaned = re.sub(r"^(the|my)\s+", "", name.lower().strip(" .!?"))
    for key in mapping:
        if key == cleaned or re.search(rf"\b{re.escape(key)}\b", cleaned):
            return key
    return None


# --- LOCAL WINDOWS TOOLS ---
def open_application(app_name: str = "") -> str:
    """Open a Windows application when asked to open, launch, or start an app.

    Args:
        app_name: Name of the app ('calculator', 'vscode', 'brave', 'notepad', 'terminal', 'spotify', 'explorer')
    """
    if not app_name.strip():
        return "No application name was provided. Ask the user which app they want to open."
    key = _match_app(app_name, OPEN_APPS)
    if not key:
        return f"App '{app_name}' is not configured."
    try:
        OPEN_APPS[key]()
        return f"Opened {key}, sir."
    except Exception as e:
        return f"Failed to open {key}: {e}"

def close_application(app_name: str = "") -> str:
    """Close a running Windows application when asked to close, quit, or exit it.

    Args:
        app_name: Name of the app ('calculator', 'notepad', 'brave', 'vscode', 'spotify', 'terminal')
    """
    if not app_name.strip():
        return "No application name was provided."
    key = _match_app(app_name, CLOSE_APPS)
    if not key:
        return f"Don't know the process name for {app_name}."
    subprocess.run(
        ["taskkill", "/F", "/IM", CLOSE_APPS[key]],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return f"Closed {key}, sir."

def calculate(expression: str = "") -> str:
    """Evaluate a math expression ONLY when the user explicitly asks to calculate specific numbers.

    Args:
        expression: A valid Python math expression using +, -, *, /, **
    """
    expression = expression.strip()
    if not expression:
        return "No math expression provided."
    if len(expression) > 60 or expression.count("**") > 1 or re.search(r"\*\*\s*\d{4,}", expression):
        return "That calculation is too large."
    allowed = set("0123456789+-*/().% ")
    if not all(c in allowed for c in expression):
        return "Invalid math expression."
    try:
        result = eval(expression, {"__builtins__": None}, {})
        return f"The exact answer is {result:,}."
    except Exception as e:
        return f"Math error: {e}"

def get_gpu_stats() -> str:
    """Get current NVIDIA RTX 3050 GPU temperature, utilization, and VRAM usage."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            encoding="utf-8",
        ).strip()
        temp, util, mem_used, mem_total = [x.strip() for x in out.split(",")]
        return f"GPU temp is {temp} degrees Celsius, load is {util} percent, using {mem_used} of {mem_total} megabytes VRAM."
    except Exception as e:
        return f"Could not read GPU stats: {e}"

def open_browser_search(query: str = "") -> str:
    """Open a Google search tab in the web browser.

    Args:
        query: The search terms to open in the browser
    """
    if not query.strip():
        return "No search query provided."
    url = f"https://www.google.com/search?q={quote_plus(query.strip())}"
    webbrowser.open(url)
    return f"Opened a browser search tab for {query}, sir."

def get_time() -> str:
    """Get the current local date and time."""
    return datetime.datetime.now().strftime("It is %I:%M %p on %A, %d %B %Y.")

def system_control(action: str = "") -> str:
    """Control volume, media playback, or lock the PC.

    Args:
        action: One of 'volume up', 'volume down', 'mute', 'play pause', 'next track', 'previous track', 'lock'
    """
    a = action.lower().strip()
    if a == "lock":
        ctypes.windll.user32.LockWorkStation()
        return "Workstation locked, sir."
    vk = _MEDIA_KEYS.get(a)
    if not vk:
        return f"Unknown action {action}."
    presses = 5 if a.startswith("volume") else 1
    for _ in range(presses):
        ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
        ctypes.windll.user32.keybd_event(vk, 0, 2, 0)
    return "Done, sir."

def _capture_screen_jpeg(max_width: int = 960) -> bytes:
    """Capture primary monitor and downscale in memory to keep visual tokens fast."""
    with mss.MSS() as sct:
        shot = sct.grab(sct.monitors[1])
        img = Image.frombytes("RGB", shot.size, shot.rgb)
    if img.width > max_width:
        ratio = max_width / img.width
        img = img.resize((max_width, int(img.height * ratio)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return buf.getvalue()

def analyze_screen(question: str = "Describe what is currently on my screen.") -> str:
    """Capture the user's screen and answer a question about what is visible.

    Args:
        question: What the user wants to know about their current screen
    """
    t0 = time.perf_counter()
    print(f"[Vision: capturing screen for '{question}']")
    try:
        img_bytes = _capture_screen_jpeg()
        print(f"[Vision: captured {len(img_bytes) // 1024} KB, querying {VISION_MODEL}...]")
        resp = ollama.chat(
            model=VISION_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are J.A.R.V.I.S., a refined, quick-witted British AI assistant. "
                        "Answer in 1 or 2 crisp spoken sentences based strictly on the screenshot. "
                        "Address the user as 'sir'. Never use markdown, asterisks, or lists."
                    ),
                },
                {
                    "role": "user",
                    "content": question.strip() or "What is on my screen?",
                    "images": [img_bytes],
                },
            ],
            think=False,
            options={"num_ctx": 2048, "num_predict": 120},
            keep_alive=0,
        )
        reply = (resp.message.content or "").strip()
        print(f"[Vision: {time.perf_counter() - t0:.2f}s]")

        def _rewarm():
            try:
                ollama.chat(
                    model=OLLAMA_MODEL,
                    messages=[{"role": "user", "content": "hi"}],
                    options={"num_ctx": 2048},
                    keep_alive="30m",
                )
            except Exception as e:
                print(f"[Re-warm warning: {e}]")

        threading.Thread(target=_rewarm, daemon=True).start()
        return reply or "I took a look at your screen, sir, but couldn't make out the details."
    except Exception as e:
        return f"I could not analyze the screen, sir: {e}"


TOOLS = [
    open_application,
    close_application,
    calculate,
    get_gpu_stats,
    open_browser_search,
    get_time,
    system_control,
    analyze_screen,
    remember_fact,
    forget_fact,
    list_memories,
    get_weather,
    get_news,
    set_timer,
    set_alarm,
    list_timers,
    cancel_timers,
]
AVAILABLE_FUNCTIONS = {fn.__name__: fn for fn in TOOLS}


def fast_path(text: str):
    """Handle deterministic local commands immediately without waiting on the LLM."""
    t = text.lower().replace("\u2019", "'").strip(" .!?")

    # Persistent memory shortcuts (handles optional comma after "that")
    m = re.match(r"^(?:(?:please|can you|jarvis)\s+)*remember\s+(?:that[\s,]+)?(.+)", t)
    if m:
        return remember_fact(m.group(1))
    m = re.match(r"^(?:(?:please|can you|jarvis)\s+)*forget\s+(?:about\s+)?(.+)", t)
    if m:
        return forget_fact(m.group(1))
    if re.search(r"\b(what do you remember|list (?:my )?memories|show (?:my )?notes)\b", t):
        return list_memories()

    # Timers, reminders, and alarms
    if re.search(r"\b(cancel|stop|clear)\s+(?:all\s+)?(?:my\s+)?(timer|timers|alarm|alarms|reminder|reminders)\b", t):
        return cancel_timers()
    if re.search(r"\b(list|check|what|show)\s+(?:my\s+|the\s+)?(?:active\s+)?(timer|timers|alarm|alarms|reminder|reminders)\b", t):
        return list_timers()

    m = re.search(r"\bremind me in\s+(.+?)\s+to\s+(.+)", t)
    if m and _parse_duration_seconds(m.group(1)) > 0:
        return set_timer(m.group(1), m.group(2))

    m = re.search(r"\b(?:set\s+(?:a\s+)?)?timer\s+for\s+(.+)", t)
    if m and _parse_duration_seconds(m.group(1)) > 0:
        parts = re.split(r"\s+(?:to|for|called|named)\s+", m.group(1), maxsplit=1)
        return set_timer(parts[0], parts[1] if len(parts) > 1 else "")

    m = re.search(r"\bset\s+(?:a\s+)?(\d+\s*(?:hour|hr|minute|min|second|sec)s?)\s+timer(?:\s+(?:for|to)\s+(.+))?", t)
    if m:
        return set_timer(m.group(1), m.group(2) or "")

    m = re.search(r"\b(?:set\s+(?:an\s+)?)?alarm\s+for\s+(.+)", t)
    if m:
        return set_alarm(m.group(1))

    # Weather
    if re.search(r"\b(weather|temperature outside|forecast)\b", t):
        m = re.search(r"\b(?:in|for|at)\s+([a-z\s]+)$", t)
        city = m.group(1).strip() if m else ""
        return get_weather(city)

    # News
    if re.search(r"\b(news|headlines)\b", t):
        m = re.search(r"\b(tech|technology|world|business|sports|science|india)\s+(?:news|headlines)\b", t)
        if m:
            return get_news(m.group(1))
        m2 = re.search(r"\b(?:news|headlines)\s+(?:about|on|for)\s+(.+)", t)
        return get_news(m2.group(1) if m2 else "")

    # Browser tab search (explicitly asked to open browser/tab)
    m = re.match(r"^(?:(?:please|can you|could you)\s+)*open\s+(?:a\s+)?(?:google|browser)\s+search\s+(?:for\s+)?(.+)", t)
    if m:
        return open_browser_search(m.group(1))

    # App launch / close
    m = re.search(r"\b(open|launch)\s+(.+)", t)
    if m and _match_app(m.group(2), OPEN_APPS):
        return open_application(m.group(2))
    m = re.search(r"\b(close|quit)\s+(.+)", t)
    if m and "jarvis" not in t and _match_app(m.group(2), CLOSE_APPS):
        return close_application(m.group(2))

    # System & media controls
    if t in (
        "lock",
        "lock pc",
        "lock my pc",
        "lock the pc",
        "lock screen",
        "lock my screen",
        "lock computer",
        "lock workstation",
    ):
        return system_control("lock")

    for phrase in _MEDIA_KEYS:
        if re.match(rf"^(?:(?:please|can you|could you)\s+)*(?:turn\s+(?:the\s+)?)?{re.escape(phrase)}\b", t):
            return system_control(phrase)

    if re.match(r"^(?:(?:please|can you|could you)\s+)*(pause|resume)\b", t) or re.fullmatch(
        r"(?:please\s+)?play(?:\s+(?:music|media|it))?", t
    ):
        return system_control("play pause")

    # System stats & time
    if "gpu" in t:
        return get_gpu_stats()
    if any(p in t for p in ["what time", "current time", "what's the time", "what is the time"]):
        return get_time()

    return None