"""Step 2.1: the actions an agent can take on a page: click, type, scroll, go back.

An action is a small dict, for example {"type": "click", "id": 7}. Later the model will answer
in exactly this shape, so whoever decides (a person now, a model later) uses the same hands.
"""

from playwright.async_api import Page

SETTLE_MS = 1000  # pause after each action so the page can react, like a person waiting
TYPING_DELAY_MS = 100  # pause between keystrokes, roughly human typing speed
LOAD_TIMEOUT_MS = 30_000


async def perform_action(page: Page, elements: list[dict], action: dict) -> str:
    """Carry out one action on the page and return a short description of what was done."""
    kind = action["type"]

    if kind in ("click", "type"):
        element = next((e for e in elements if e["id"] == action["id"]), None)
        if element is None:
            raise ValueError(f'No element [{action["id"]}] on screen')
        x = element["x"] + element["width"] / 2
        y = element["y"] + element["height"] / 2
        await page.mouse.move(x, y, steps=10)  # glide there so hover menus open, like a real mouse
        await page.mouse.click(x, y)
        label = f'[{element["id"]}] {element["kind"]} "{element["text"]}"'
        if kind == "type":
            await page.keyboard.type(action["text"], delay=TYPING_DELAY_MS)
            description = f'typed "{action["text"]}" into {label}'
        else:
            description = f"clicked {label}"

    elif kind == "scroll":
        if action["direction"] not in ("up", "down"):
            raise ValueError('Scroll direction must be "up" or "down"')
        height = await page.evaluate("window.innerHeight")
        sign = 1 if action["direction"] == "down" else -1
        await page.mouse.wheel(0, sign * height * 0.8)  # keep a bit of the old view, like a person
        description = f'scrolled {action["direction"]}'

    elif kind == "back":
        await page.go_back(wait_until="load", timeout=LOAD_TIMEOUT_MS)
        description = "went back"

    else:
        raise ValueError(f"Unknown action type: {kind}")

    await page.wait_for_timeout(SETTLE_MS)
    await page.wait_for_load_state("load", timeout=LOAD_TIMEOUT_MS)
    return description
