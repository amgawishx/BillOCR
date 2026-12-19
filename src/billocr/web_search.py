"""Identifier lookup: one camoufox browser instance per invocation
(persistent profile directory; geoip keeps the local-IP geolocation
consistent; humanize supplies realistic typing and mouse cadence). Each code
traverses the provider chain on the shared page; the first host returning a
results list prevails.

Set BILL_OCR_BROWSER_PROFILE / BILL_OCR_BROWSER_OS to adjust the browser.
The browser stacks import lazily inside the calls: importing this module
must never require the [web] extra.
"""

import asyncio
import logging
import os

from pathlib import Path

LOGGER = logging.getLogger("web_search")

# Locale params (&hl=..&gl=..) narrow results per deployment market; the
# defaults search without locale narrowing.
HOSTS: dict[str, list] = {
    "google": ['https://www.google.com/search?q="{}"'],
    "ddg": [
        'https://duckduckgo.com/?q="{}"',
        'https://lite.duckduckgo.com/lite/?q="{}"',
    ],
    "bing": ['https://www.bing.com/search?q="{}"'],
    "brave": ['https://search.brave.com/search?q="{}"'],
}

# ddg ordered first: it responded fastest and most reliably during testing;
# the remainder of the chain serves as fallback should ddg degrade.
CHAIN = ("ddg", "google", "bing", "brave")

PER_REQUEST_TIMEOUT = 0.3


async def _search_once(page, code: str) -> list[str] | None:
    """Traverses the provider chain for one code and returns the first
    results list obtained, or None if every host timed out."""
    from playwright.async_api import TimeoutError

    for provider in CHAIN:
        LOGGER.info(f"Attempting provider '{provider}'.")
        for host in HOSTS[provider]:
            await asyncio.sleep(
                PER_REQUEST_TIMEOUT
            )  # throttles consecutive navigations (single page, single context)
            try:
                await page.goto(host.format(code))
                await page.wait_for_selector("h3")
                titles = await page.locator("h3").all_inner_texts()
                return titles
            except TimeoutError:
                LOGGER.error("Host provider timed out.")
    LOGGER.error("All providers timed out; no results were retrieved, or the host IP was flagged by the search provider.")
    return None


async def exact_web_search(codes: list[str]) -> dict[str, list[str]]:
    """Searches each code in sequence within a single browser context and
    returns {code: [titles]} (an empty list where no results were found)."""
    from camoufox.async_api import AsyncCamoufox

    results: dict[str, list[str]] = {}
    async with AsyncCamoufox(
        persistent_context=True,  # yields a BrowserContext, not a Browser
        user_data_dir=os.environ.get("BILL_OCR_BROWSER_PROFILE")
        or str(Path.home() / ".billocr-browser"),
        headless=False,  # a visible window helps maintain persistent profile integrity
        os=os.environ.get("BILL_OCR_BROWSER_OS") or "windows",
        geoip=True,  # consistent local-IP geolocation
        humanize=True,  # disabled by default in camoufox; supplies realistic typing/mouse cadence
    ) as context:
        page = await context.new_page()
        for code in codes:
            results[code] = await _search_once(page, code) or []
    return results
