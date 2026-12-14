"""Step 4.1: keep a record of what was on screen at every step, so that what the persona says about
the site afterwards can be checked against it.

The model sometimes says things about a site that are not true. One review complained that
docs.python.org had no search bar, while a "Quick search" box was on screen at step 1. A report
should not blame the site for the model's own mistakes, so claims will be checked against this
record (step 4.2).

The record holds the clickable elements only (what marks.py finds), written the way the model was
shown them: '[7] input:search "Quick search"'. The number matches the box on that step's
screenshot (output/step_01.png for step 1). Plain text and headings are not in it.
"""

import re


def record_screen(step: int, url: str, elements: list[dict]) -> dict:
    """What was on screen when step `step` was chosen: the page, and every clickable element on it."""
    return {
        "step": step,
        "url": url,
        "elements": [f'[{e["id"]}] {e["kind"]} "{e["text"]}"' for e in elements],
    }


def find_on_screen(screens: list[dict], words: list[str]) -> list[str]:
    """Find the elements in the record that contain any of `words`, and say where each was seen, for
    example 'step 1: [7] input:search "Quick search"'. Capitalisation does not matter, and a word
    must match from the start of a word: "search" also finds "Searching", but "go" does not find "Category"."""
    patterns = [re.compile(rf"\b{re.escape(word.strip())}", re.IGNORECASE) for word in words if word.strip()]
    return [
        f'step {screen["step"]}: {element}'
        for screen in screens
        for element in screen["elements"]
        if any(pattern.search(element) for pattern in patterns)
    ]
