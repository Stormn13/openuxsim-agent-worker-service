"""Step 1.1: open a web page and capture what the agent "sees".

Run it:  python capture.py https://example.com
"""

import asyncio
import sys
from pathlib import Path

from playwright.async_api import Page, ViewportSize, async_playwright

from marks import draw_marks, find_interactive_elements

VIEWPORT: ViewportSize = {"width": 1280, "height": 800}
TIMEOUT_MS = 30_000
OUTPUT_DIR = Path(__file__).parent / "output"


async def observe(page: Page) -> tuple[bytes, list[dict]]:
    """Take a screenshot of what is on screen right now and find the interactive elements on it."""
    screenshot = await page.screenshot()
    elements = await find_interactive_elements(page)
    return screenshot, elements


async def capture_page(url: str, headless: bool = True) -> tuple[bytes, str, list[dict]]:
    """Open `url` in Chromium and return (screenshot as PNG bytes, page HTML, interactive elements)."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=headless)
        try:
            page = await browser.new_page(viewport=VIEWPORT)
            await page.goto(url, wait_until="load", timeout=TIMEOUT_MS)
            screenshot, elements = await observe(page)
            html = await page.content()
            return screenshot, html, elements
        finally:
            await browser.close()


def main() -> None:
    """Command-line wrapper: capture a URL and save the results to output/."""
    if len(sys.argv) != 2:
        print("Usage: python capture.py <url>")
        sys.exit(1)
    url = sys.argv[1]

    screenshot, html, elements = asyncio.run(capture_page(url))
    marked = draw_marks(screenshot, elements)

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "screenshot.png").write_bytes(screenshot)
    (OUTPUT_DIR / "marked.png").write_bytes(marked)
    (OUTPUT_DIR / "page.html").write_text(html, encoding="utf-8")

    for element in elements:
        print(f'[{element["id"]}] {element["kind"]} "{element["text"]}"')
    print(f"Found {len(elements)} interactive elements.")
    print(f"Saved screenshot.png, marked.png and page.html to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
