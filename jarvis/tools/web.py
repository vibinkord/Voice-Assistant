"""DuckDuckGo search, Google News RSS, and current weather."""

from __future__ import annotations

import logging
import re
import webbrowser
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import requests
from ddgs import DDGS

from jarvis.core.config import CONFIG
from jarvis.tools.registry import tool

logger = logging.getLogger(__name__)


@tool(risk="confirm")
def open_browser_search(query: str) -> str:
    """Open a Google search for the specified query in the default browser.

    Args:
        query: Search terms
    """
    clean = query.strip()
    if not clean:
        return "Please provide search terms."
    try:
        opened = webbrowser.open(f"https://www.google.com/search?q={quote_plus(clean)}")
        return f"Opened a browser search for {clean}." if opened else "The browser did not accept the search request."
    except Exception as exc:
        logger.exception("Could not open browser search")
        return f"Could not open browser search: {exc}"


@tool(risk="safe")
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for current information.

    Args:
        query: Search terms
        max_results: Maximum result count (1 to 8)
    """
    clean = re.sub(r"[^\w\s'-]", " ", query).strip()
    if not clean:
        return "Please provide a search query."
    try:
        with DDGS() as search:
            results = list(search.text(clean, region="in-en", max_results=max(1, min(max_results, 8))))
        if results:
            return "\n".join(
                f"{i}. {(item.get('title') or '').strip()}: "
                f"{(item.get('body') or item.get('snippet') or '').strip()}"
                for i, item in enumerate(results, 1)
            )
    except Exception as exc:
        logger.warning("DDGS search failed; trying Google News RSS: %s", exc)
    return _news_rss(clean, max_results)


def _news_rss(query: str, limit: int = 5) -> str:
    try:
        url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
        response = requests.get(url, headers={"User-Agent": "Jarvis/1.0"}, timeout=6)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        return "\n".join(
            f"{i}. {item.findtext('title', '').strip()}"
            for i, item in enumerate(root.findall(".//item")[:max(1, min(limit, 8))], 1)
        ) or "No live search results were found."
    except (requests.RequestException, ET.ParseError) as exc:
        logger.exception("Google News RSS request failed")
        return f"Search providers are unavailable: {exc}"


@tool(risk="safe")
def get_weather(city: str = "") -> str:
    """Get current weather for a city, defaulting to Coonoor.

    Args:
        city: City name, or blank for the configured default
    """
    place = (city or CONFIG.default_weather_city).strip()
    try:
        response = requests.get(
            f"https://wttr.in/{quote_plus(place)}?format=j1",
            headers={"User-Agent": "Jarvis/1.0"},
            timeout=6,
        )
        response.raise_for_status()
        current = response.json()["current_condition"][0]
        desc = current["weatherDesc"][0]["value"].lower()
        return (
            f"In {place}, it is {current['temp_C']} degrees Celsius and {desc}, "
            f"feeling like {current['FeelsLikeC']} with {current['humidity']} percent humidity."
        )
    except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
        logger.exception("Weather lookup failed")
        return f"Weather service unavailable: {exc}"


@tool(risk="safe")
def get_news(topic: str = "") -> str:
    """Fetch current news headlines from Google News RSS.

    Args:
        topic: Optional subject such as technology, world, business, sports, or science
    """
    topics = {
        "tech": "TECHNOLOGY", "technology": "TECHNOLOGY", "world": "WORLD",
        "business": "BUSINESS", "sports": "SPORTS", "science": "SCIENCE",
    }
    topic_key = topic.strip().lower()
    if topic_key in topics:
        url = f"https://news.google.com/rss/headlines/section/topic/{topics[topic_key]}?hl=en-IN&gl=IN&ceid=IN:en"
    elif topic_key:
        url = f"https://news.google.com/rss/search?q={quote_plus(topic_key)}&hl=en-IN&gl=IN&ceid=IN:en"
    else:
        url = "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en"
    try:
        response = requests.get(url, headers={"User-Agent": "Jarvis/1.0"}, timeout=6)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        titles = [item.findtext("title", "").strip() for item in root.findall(".//item")[:3]]
        return "\n".join(title for title in titles if title) or "No current headlines were found."
    except (requests.RequestException, ET.ParseError) as exc:
        logger.exception("News lookup failed")
        return f"News service unavailable: {exc}"
