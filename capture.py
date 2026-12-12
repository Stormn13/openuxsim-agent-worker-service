"""Step 1.1: open a web page and capture what the agent "sees".

Run it:  python capture.py https://example.com
"""

import asyncio
import sys
from pathlib import Path

from playwright.async_api import async_playwright

VIEWPORT = {"width": 1280, "height": 800}
TIMEOUT_MS = 30_000
OUTPUT_DIR = Path(__file__).parent / "output"


async def capture_page(url: str, headless: bool = True) -> tuple[bytes, str]:
    """Open `url` in Chromium and return (screenshot as PNG bytes, page HTML)."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=headless)
        try:
            page = await browser.new_page(viewport=VIEWPORT)
            await page.goto(url, wait_until="load", timeout=TIMEOUT_MS)
            screenshot = await page.screenshot()
            html = await page.content()
            return screenshot, html
        finally:
            await browser.close()


def main() -> None:
    """Command-line wrapper: capture a URL and save the results to output/."""
    if len(sys.argv) != 2:
        print("Usage: python capture.py <url>")
        sys.exit(1)
    url = sys.argv[1]

    screenshot, html = asyncio.run(capture_page(url))

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "screenshot.png").write_bytes(screenshot)
    (OUTPUT_DIR / "page.html").write_text(html, encoding="utf-8")
    print(f"Saved screenshot.png and page.html to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
