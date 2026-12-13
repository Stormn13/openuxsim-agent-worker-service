"""Step 2.1: the actions an agent can take on a page: click, type, press Enter, scroll, go back.

An action is a small dict, for example {"type": "click", "id": 7}. Later the model will answer
in exactly this shape, so whoever decides (a person now, a model later) uses the same hands.
"""

from playwright.async_api import Page
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

SETTLE_MS = 1000  # pause after each action so the page can react, like a person waiting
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


async def perform_action(page: Page, elements: list[dict], action: dict) -> str:
    """Carry out one action on the page and return a short description of what was done."""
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
        await page.go_back(wait_until="load", timeout=LOAD_TIMEOUT_MS)
        description = "went back"

    else:
        raise ValueError(f"Unknown action type: {kind}")

    await page.wait_for_timeout(SETTLE_MS)
    await page.wait_for_load_state("load", timeout=LOAD_TIMEOUT_MS)
    return description
