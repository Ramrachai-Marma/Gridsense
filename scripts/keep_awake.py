"""Keep the Streamlit Community Cloud dashboard awake (decision #71).

Streamlit puts a free app to sleep after a period without visitors, and only a real browser
session counts as a visit (a plain HTTP ping does not). This script opens the dashboard in a
headless Chromium, clicks "Yes, get this app back up!" if the app is asleep, and waits until the
dashboard has rendered. The dashboard itself wakes the API, so one visit warms the whole stack.

    python scripts/keep_awake.py [URL]

Exit code 1 if the dashboard did not render within the timeout.
"""

from __future__ import annotations

import sys
import time

from playwright.sync_api import Page, sync_playwright

URL = "https://gridsense-forecast.streamlit.app"
WAKE_BUTTON = "get this app back up"
RENDERED_HEADING = "Day-ahead electricity forecast"  # title of the dashboard's start page
TIMEOUT_S = 240


def rendered(page: Page) -> bool:
    """True once the Streamlit app (inside Streamlit Cloud's iframe) shows its content."""
    for frame in page.frames:
        try:
            if frame.get_by_role("heading", name=RENDERED_HEADING, exact=True).first.is_visible():
                return True
        except Exception:  # noqa: BLE001 - frames come and go while the app starts
            continue
    return False


def visit(url: str) -> bool:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=90_000)
        deadline = time.monotonic() + TIMEOUT_S
        woke = False
        while time.monotonic() < deadline:
            button = page.get_by_role("button", name=WAKE_BUTTON)
            if not woke and button.count() and button.first.is_visible():
                print("app was asleep: waking it up")
                button.first.click()
                woke = True
            if rendered(page):
                page.wait_for_timeout(20_000)  # let the dashboard call (and wake) the API
                print(f"dashboard rendered{' after wake-up' if woke else ''}")
                browser.close()
                return True
            page.wait_for_timeout(3_000)
        print(f"dashboard did not render within {TIMEOUT_S} s", file=sys.stderr)
        browser.close()
        return False


if __name__ == "__main__":
    sys.exit(0 if visit(sys.argv[1] if len(sys.argv) > 1 else URL) else 1)
