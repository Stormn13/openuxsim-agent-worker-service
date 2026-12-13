"""Step 2.3: what the agent remembers between steps.

The model forgets everything between calls, so we keep a short diary and send it every time:
what it did, what happened after, and (for the last few steps) why it did it.
"""

from dataclasses import dataclass

RECENT_THOUGHTS = 3  # show the model its own reasoning for this many recent steps
THOUGHT_CHARS = 300  # and cut each one to this length, so a long-winded thought cannot fill the prompt
REPEAT_WARNING = 2  # warn the model once the same action has changed nothing this many times in a row
NO_CHANGE = "same page, and the clickable elements did not change"


@dataclass
class Step:
    thought: str  # why the model chose the action
    action: str  # what was done, for example 'clicked [3] link "Learn"'
    outcome: str = ""  # what happened, filled in once we have seen the next screen
    frustration: int = 0  # how frustrated the persona felt when choosing it (0 calm, 10 about to leave)
    url: str = ""  # the page it was chosen on (step 3.4, for the report)
    wait_seconds: float = 0.0  # how long the page was busy after it (step 3.4, for the report)


def describe_change(old_url: str, old_elements: list[dict], new_url: str, new_elements: list[dict]) -> str:
    """Say what an action changed, by comparing the screen before it with the screen after it."""
    if new_url != old_url:
        return f"now on {new_url}"
    # Same address: compare the clickable elements (what they are, what they say, where they are).
    before = [(e["kind"], e["text"], e["x"], e["y"]) for e in old_elements]
    after = [(e["kind"], e["text"], e["x"], e["y"]) for e in new_elements]
    return NO_CHANGE if before == after else "same page, but the clickable elements changed"


def count_repeats(history: list[Step]) -> int:
    """How many times in a row the last action was done without changing anything."""
    count = 0
    for step in reversed(history):
        if step.action != history[-1].action or step.outcome != NO_CHANGE:
            break
        count += 1
    return count


def format_history(history: list[Step]) -> str:
    """Write the steps so far as text for the model, with a warning if it is going in circles."""
    if not history:
        return "none yet"
    lines = []
    for number, step in enumerate(history, start=1):
        lines.append(f"{number}. {step.action} -> {step.outcome}")
        if number > len(history) - RECENT_THOUGHTS:
            lines.append(f"   (why: {step.thought[:THOUGHT_CHARS]}; frustration {step.frustration}/10)")
    repeats = count_repeats(history)
    if repeats >= REPEAT_WARNING:
        lines.append(f"Warning: you did the same thing {repeats} times in a row and nothing changed. "
                     "Doing it again will not help: try something different.")
    return "\n".join(lines)
