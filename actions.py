"""Step 2.1: the actions an agent can take on a page: click, type, press Enter, scroll, go back.

An action is a small dict, for example {"type": "click", "id": 7}. Later the model will answer
in exactly this shape, so whoever decides (a person now, a model later) uses the same hands.

Step 3.2: after an action, settle() waits until the page has finished reacting and says how long
that took, so slow pages and slow devices can be felt and measured.
"""

import time

from playwright.async_api import Page, Request
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

SETTLE_MS = 1000  # always pause this long after an action so the page can react, like a person waiting
QUIET_S = 0.5  # the page has finished once no download has been running for this long
MAX_WAIT_S = 20  # stop waiting after this long and carry on with whatever is on screen
NOTICE_WAIT_S = 1.0  # a person notices waits from about this long; shorter ones are not mentioned
# Downloads a person does not wait for: connections that stay open, streaming video or sound,
# and pages fetched ahead of time in case they are opened next.
NOT_WAITED_FOR = {"websocket", "eventsource", "media", "ping", "prefetch"}
TYPING_DELAY_MS = 100  # pause between keystrokes, roughly human typing speed
FOCUS_TIMEOUT_MS = 3000  # how long to wait, after clicking, for a text cursor to appear in a field

# True when the keyboard cursor is in something you can type into.
CURSOR_IN_FIELD_JS = """() => {
  const el = document.activeElement;
  return !!el && (el.isContentEditable || el.tagName === "INPUT" || el.tagName === "TEXTAREA");
}"""
LOAD_TIMEOUT_MS = 30_000

# Element kinds (from marks.py) that take typed text. A combobox is often a search box with suggestions.
TEXT_FIELD_KINDS = {
    "input:text", "input:search", "input:email", "input:password", "input:url", "input:tel",
    "input:number", "textarea", "textbox", "combobox",
}


class NetworkActivity:
    """Keeps track of the page's downloads that are still running, and when that last changed.
    Create it right after opening the page, so it sees every download from then on."""

    def __init__(self, page: Page) -> None:
        self.running: set[Request] = set()
        self.last_change = time.perf_counter()
        page.on("request", self._started)
        page.on("requestfinished", self._ended)
        page.on("requestfailed", self._ended)

    def _started(self, request: Request) -> None:
        if request.resource_type in NOT_WAITED_FOR or request.headers.get("purpose") == "prefetch":
            return
        self.running.add(request)
        self.last_change = time.perf_counter()

    def _ended(self, request: Request) -> None:
        if request in self.running:
            self.running.discard(request)
            self.last_change = time.perf_counter()


async def settle(page: Page, network: NetworkActivity, started: float | None = None) -> float:
    """Wait like a person until the page has finished reacting: at least SETTLE_MS, then until no
    download has run for QUIET_S. Return how many seconds the page was busy since `started`
    (default: now), at most MAX_WAIT_S."""
    started = time.perf_counter() if started is None else started
    await page.wait_for_timeout(SETTLE_MS)
    while time.perf_counter() - started < MAX_WAIT_S:
        if not network.running and time.perf_counter() - network.last_change >= QUIET_S:
            break
        await page.wait_for_timeout(100)
    busy_until = time.perf_counter() if network.running else network.last_change
    return min(max(busy_until - started, 0.0), float(MAX_WAIT_S))


def describe_wait(seconds: float) -> str:
    """Put a wait into words for the model, or "" if it was too short for a person to notice."""
    if seconds >= MAX_WAIT_S:
        return f"still loading after {MAX_WAIT_S} s"
    if seconds >= NOTICE_WAIT_S:
        return f"it took {seconds:.1f} s to load"
    return ""


async def perform_action(page: Page, elements: list[dict], action: dict) -> str:
    """Carry out one action on the page and return a short description of what was done.
    It does not wait for the page to react: call settle() after it for that."""
    kind = action["type"]
    if kind == "type" and not action.get("text"):
        raise ValueError("type needs the text to type")

    if kind == "type" and action.get("id") is None and not await page.evaluate(CURSOR_IN_FIELD_JS):
        # No field given and the cursor is not in one. If the screen has just one text field, a person
        # would simply click it; with several (or none) we cannot guess, so say which ones there are.
        fields = [e for e in elements if e["kind"] in TEXT_FIELD_KINDS]
        if len(fields) != 1:
            numbers = ", ".join(f'[{e["id"]}]' for e in fields) or "none"
            raise ValueError(
                f"no text field has the cursor, so give the number of the field to type into "
                f"(text fields on screen: {numbers})"
            )
        action = {**action, "id": fields[0]["id"]}

    if kind == "type" and action.get("id") is None:
        # No element given and the cursor is in a field: type there, like a person who just clicked it.
        await page.keyboard.type(action["text"], delay=TYPING_DELAY_MS)
        description = f'typed "{action["text"]}" where the cursor was'

    elif kind in ("click", "type"):
        if action.get("id") is None:
            raise ValueError("click needs the number of the element to click")
        element = next((e for e in elements if e["id"] == action["id"]), None)
        if element is None:
            raise ValueError(f'there is no element [{action["id"]}] on screen')
        x = element["x"] + element["width"] / 2
        y = element["y"] + element["height"] / 2
        await page.mouse.move(x, y, steps=10)  # glide there so hover menus open, like a real mouse
        await page.mouse.click(x, y)
        label = f'[{element["id"]}] {element["kind"]} "{element["text"]}"'
        if kind == "type":
            # Like a person, wait to see the cursor in a field before typing; keys sent too early
            # (while a search pop-up is still opening, say) are lost.
            try:
                await page.wait_for_function(CURSOR_IN_FIELD_JS, timeout=FOCUS_TIMEOUT_MS)
            except PlaywrightTimeoutError:
                raise ValueError(f"clicked {label} but no text field took the cursor") from None
            await page.keyboard.type(action["text"], delay=TYPING_DELAY_MS)
            description = f'typed "{action["text"]}" into {label}'
        else:
            description = f"clicked {label}"

    elif kind == "press_enter":
        # Goes to whatever has the cursor: submits a search box or form, or presses a selected button.
        await page.keyboard.press("Enter")
        description = "pressed Enter"

    elif kind == "scroll":
        if action["direction"] not in ("up", "down"):
            raise ValueError('Scroll direction must be "up" or "down"')
        height = await page.evaluate("window.innerHeight")
        sign = 1 if action["direction"] == "down" else -1
        await page.mouse.wheel(0, sign * height * 0.8)  # keep a bit of the old view, like a person
        description = f'scrolled {action["direction"]}'

    elif kind == "back":
        await page.go_back(wait_until="commit", timeout=LOAD_TIMEOUT_MS)  # settle() waits for the rest
        description = "went back"

    else:
        raise ValueError(f"Unknown action type: {kind}")

    return description
