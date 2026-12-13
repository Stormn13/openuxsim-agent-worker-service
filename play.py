"""Step 2.1: drive a browser by hand, using the same actions the agent will use.

Run it:  python play.py https://react.dev
Then type commands:  click 7 | type 3 hello world | type hello | enter | scroll down | scroll up | back | quit
("type hello" without a number types where the cursor is, or into the only text field on screen.)
"""

import asyncio
import sys

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

from actions import NetworkActivity, perform_action, settle
from capture import OUTPUT_DIR, TIMEOUT_MS, VIEWPORT, observe
from marks import draw_marks

HEADLESS = True  # set to False to watch the browser window while you play
HELP = "Commands: click <n> | type <n> <text> | type <text> | enter | scroll down | scroll up | back | quit"


async def play(url: str) -> None:
    """Open `url`, then loop: save a marked screenshot, list the elements, read a command, do it."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    for old in OUTPUT_DIR.glob("step_*.png"):
        old.unlink()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=HEADLESS)
        try:
            page = await browser.new_page(viewport=VIEWPORT)
            network = NetworkActivity(page)
            await page.goto(url, wait_until="load", timeout=TIMEOUT_MS)
            step = 0
            while True:
                screenshot, elements = await observe(page)
                path = OUTPUT_DIR / f"step_{step:02d}.png"
                path.write_bytes(draw_marks(screenshot, elements))
                print(f"\n--- Step {step}: {page.url}  (saved {path.name})")
                for element in elements:
                    print(f'[{element["id"]}] {element["kind"]} "{element["text"]}"')

                # input() would freeze the browser connection while waiting, so run it on a thread.
                try:
                    words = (await asyncio.to_thread(input, "> ")).split()
                except EOFError:
                    break
                if not words:
                    continue
                if words[0] == "quit":
                    break

                try:
                    if words[0] == "click" and len(words) == 2:
                        action = {"type": "click", "id": int(words[1])}
                    elif words[0] == "type" and len(words) >= 3 and words[1].isdigit():
                        action = {"type": "type", "id": int(words[1]), "text": " ".join(words[2:])}
                    elif words[0] == "type" and len(words) >= 2:
                        action = {"type": "type", "text": " ".join(words[1:])}
                    elif words[0] == "enter":
                        action = {"type": "press_enter"}
                    elif words[0] == "scroll" and len(words) == 2:
                        action = {"type": "scroll", "direction": words[1]}
                    elif words[0] == "back":
                        action = {"type": "back"}
                    else:
                        print(HELP)
                        continue
                    done = await perform_action(page, elements, action)
                    print(f"{done} (the page was busy for {await settle(page, network):.1f} s)")
                    step += 1
                except (ValueError, PlaywrightError) as error:
                    print(f"Could not do that: {error}")
        finally:
            await browser.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python play.py <url>")
        sys.exit(1)
    asyncio.run(play(sys.argv[1]))
