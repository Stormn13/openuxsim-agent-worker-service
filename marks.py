"""Step 1.2: Set-of-Mark. Number the things a person could click and draw them on the screenshot.

Any model that can read images can then answer "click 7" instead of guessing pixel positions.
"""

import io

from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import Page

# Runs inside the browser. Returns the interactive elements a person could use right now.
FIND_ELEMENTS_JS = """
() => {
  const SELECTOR = [
    "a[href]", "button", "input:not([type=hidden])", "select", "textarea", "summary",
    "[role=button]", "[role=link]", "[role=checkbox]", "[role=radio]", "[role=tab]",
    "[role=menuitem]", "[role=switch]", "[role=combobox]", "[role=textbox]",
    "[contenteditable=true]",
  ].join(",");
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const boxes = new Map();  // element -> the area of the screen where it can be clicked

  // Pass 1: walk the page's links, buttons and fields.
  for (const el of document.querySelectorAll(SELECTOR)) {
    // Too small to see, or outside the visible window.
    const box = el.getBoundingClientRect();
    if (box.width < 2 || box.height < 2) continue;
    if (box.bottom <= 0 || box.right <= 0 || box.top >= vh || box.left >= vw) continue;

    // Hidden with CSS.
    const style = getComputedStyle(el);
    if (style.visibility === "hidden" || Number(style.opacity) === 0) continue;

    // Covered by something else (a cookie banner, a modal...): check what is on top at its centre.
    const cx = Math.min(Math.max(box.left + box.width / 2, 0), vw - 1);
    const cy = Math.min(Math.max(box.top + box.height / 2, 0), vh - 1);
    const onTop = document.elementFromPoint(cx, cy);
    if (!onTop || !el.contains(onTop)) continue;

    boxes.set(el, { left: box.left, top: box.top, right: box.right, bottom: box.bottom });
  }

  // An element that contains other clickable things is a container (a pop-up's backdrop, a card
  // with buttons inside), not a target: keep only the innermost ones. A <button> inside an <a>
  // becomes just the <button>, and clicking it still follows the link.
  const isContainer = (el) => [...boxes.keys()].some((other) => other !== el && el.contains(other));
  for (const el of [...boxes.keys()]) {
    if (isContainer(el)) boxes.delete(el);
  }

  // Pass 2: some links are bigger than their own box (sites often stretch an invisible layer
  // over a whole card). Probe the screen every STEP pixels and add anything clickable we missed,
  // using the area where it was hit as its box.
  const STEP = 20;
  const extra = new Map();
  const containers = new Set();
  for (let y = STEP / 2; y < vh; y += STEP) {
    for (let x = STEP / 2; x < vw; x += STEP) {
      const el = document.elementFromPoint(x, y)?.closest(SELECTOR);
      if (!el || boxes.has(el) || containers.has(el)) continue;
      if (!extra.has(el) && isContainer(el)) {
        containers.add(el);
        continue;
      }
      const cell = { left: x - STEP / 2, top: y - STEP / 2, right: x + STEP / 2, bottom: y + STEP / 2 };
      const b = extra.get(el);
      extra.set(el, b ? {
        left: Math.min(b.left, cell.left), top: Math.min(b.top, cell.top),
        right: Math.max(b.right, cell.right), bottom: Math.max(b.bottom, cell.bottom),
      } : cell);
    }
  }
  for (const [el, b] of extra) boxes.set(el, b);

  // What a person would read on it. Never read the contents of a password field.
  const labelOf = (el) => (
    el.innerText ||
    el.getAttribute("aria-label") ||
    [...(el.labels || [])].map((label) => label.innerText.trim()).find(Boolean) ||  // a form field's <label>
    el.getAttribute("placeholder") ||
    (el.type === "password" ? "" : el.value) ||
    el.getAttribute("title") ||
    [...el.querySelectorAll("img")].map((img) => img.alt).find(Boolean) ||
    el.querySelector("svg title")?.textContent ||
    el.querySelector("[aria-label]")?.getAttribute("aria-label") ||
    ""
  ).trim().replace(/\\s+/g, " ").slice(0, 80);

  // Number them in page order, and clip each box to the visible window.
  const inPageOrder = [...boxes.entries()].sort(([a], [b]) =>
    a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1);

  return inPageOrder.map(([el, b]) => {
    const role = el.getAttribute("role");
    const tag = el.tagName.toLowerCase();
    const left = Math.max(0, Math.round(b.left));
    const top = Math.max(0, Math.round(b.top));
    return {
      kind: role || (tag === "input" ? `input:${el.type}` : tag),
      text: labelOf(el),
      x: left,
      y: top,
      width: Math.min(vw, Math.round(b.right)) - left,
      height: Math.min(vh, Math.round(b.bottom)) - top,
    };
  });
}
"""

# Neighbouring boxes get different colours so they are easy to tell apart.
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080", "#9a6324", "#800000"]


async def find_interactive_elements(page: Page) -> list[dict]:
    """Return the visible, uncovered interactive elements on the page, numbered from 1."""
    elements = await page.evaluate(FIND_ELEMENTS_JS)
    for number, element in enumerate(elements, start=1):
        element["id"] = number
    return elements


def draw_marks(screenshot: bytes, elements: list[dict]) -> bytes:
    """Return a copy of the screenshot with a numbered box drawn over each element."""
    image = Image.open(io.BytesIO(screenshot)).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=14)

    for element in elements:
        color = COLORS[element["id"] % len(COLORS)]
        left, top = element["x"], element["y"]
        right, bottom = left + element["width"], top + element["height"]
        draw.rectangle((left, top, right, bottom), outline=color, width=2)

        # The number sits just above the box's top-left corner, or inside it if there is no room above.
        label = str(element["id"])
        _, _, text_w, text_h = draw.textbbox((0, 0), label, font=font, anchor="lt")
        tag_left = max(left, 0)
        tag_top = top - text_h - 4 if top - text_h - 4 >= 0 else max(top, 0)
        draw.rectangle((tag_left, tag_top, tag_left + text_w + 6, tag_top + text_h + 4), fill=color)
        draw.text((tag_left + 3, tag_top + 2), label, fill="white", font=font, anchor="lt")

    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()
