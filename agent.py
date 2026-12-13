"""Step 2.2: connect a model. It looks at the marked screenshot and decides the next action.

Run it:  python agent.py https://react.dev "Find the documentation page for the useState hook"

Works with any OpenAI-compatible API. By default it uses a local Ollama model. To switch provider,
set MODEL_BASE_URL, MODEL_API_KEY and MODEL_NAME (for example to OpenRouter, Groq or OpenAI).
"""

import asyncio
import base64
import os
import sys
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright
from pydantic import BaseModel, Field, SecretStr

from actions import perform_action
from capture import OUTPUT_DIR, TIMEOUT_MS, VIEWPORT, observe
from marks import draw_marks
from memory import Step, count_repeats, describe_change, format_history

MODEL_BASE_URL = os.environ.get("MODEL_BASE_URL", "http://localhost:11434/v1")
MODEL_API_KEY = os.environ.get("MODEL_API_KEY", "ollama")  # Ollama ignores it, but the client needs one
MODEL_NAME = os.environ.get("MODEL_NAME", "qwen3-vl:4b-instruct")
MAX_STEPS = 15
REPEAT_LIMIT = 4  # stop as "stuck" once the same action has changed nothing this many times in a row
HEADLESS = True  # set to False to watch the browser window while the agent works
MAX_ANSWER_TOKENS = 500  # a normal answer is ~100 tokens; this stops a model that gets stuck repeating itself

SYSTEM_PROMPT = """You are a person using a website to reach a goal.
Each turn you see a screenshot of your screen. Everything you can click has a numbered box,
and the same numbers are listed as text with their labels.

Choose exactly one action per turn:
- click: click element `id`
- type: type `text`. Give the `id` of a text field to click it first, or leave `id` empty
  to type where the cursor already is (for example right after clicking a field), or into the
  only text field on screen
- press_enter: press the Enter key, for example to search after typing in a search box
- scroll: scroll `direction` "up" or "down" to see more of the page
- back: go back to the previous page
- done: the goal is reached
- give_up: you cannot see any way to reach the goal

Only use numbers from the current list. Numbers change after every action.
"Steps so far" shows what you did, what happened after, and why you did it. If an action
changed nothing, doing it again will not help: try something else.
Write your thought first: what you see, and why you pick this action."""


# One shape per action, each with exactly the fields it needs. Once the model picks "type" it
# has to write the text, and so on. These dicts are what `perform_action` already takes.
class Click(BaseModel):
    type: Literal["click"]
    id: int = Field(description="Number of the element to click")


class TypeText(BaseModel):
    type: Literal["type"]
    text: str = Field(min_length=1, description="The text to type")
    id: int | None = Field(default=None, description="Field to click first; empty = where the cursor is")


class PressEnter(BaseModel):
    type: Literal["press_enter"]


class Scroll(BaseModel):
    type: Literal["scroll"]
    direction: Literal["up", "down"]


class Back(BaseModel):
    type: Literal["back"]


class Done(BaseModel):
    type: Literal["done"]


class GiveUp(BaseModel):
    type: Literal["give_up"]


class Decision(BaseModel):
    """The model's answer for one step. `thought` comes first so the model reasons before it chooses."""

    thought: str = Field(description="What you see and why you choose this action")
    action: Click | TypeText | PressEnter | Scroll | Back | Done | GiveUp = Field(discriminator="type")


# The token limit goes in `extra_body` as "max_tokens", because LangChain's own setting is sent
# under a newer name that Ollama ignores.
LLM = ChatOpenAI(
    model=MODEL_NAME,
    base_url=MODEL_BASE_URL,
    api_key=SecretStr(MODEL_API_KEY),
    extra_body={"max_tokens": MAX_ANSWER_TOKENS},
)


async def decide_action(
    goal: str, url: str, marked_screenshot: bytes, elements: list[dict], history: list[Step]
) -> Decision:
    """Ask the model for the next action, given the goal, the screen and what was done so far."""
    element_list = "\n".join(f'[{e["id"]}] {e["kind"]} "{e["text"]}"' for e in elements) or "(none)"
    steps_so_far = format_history(history)
    image = base64.b64encode(marked_screenshot).decode("ascii")

    message = HumanMessage(content=[
        {"type": "text", "text": (
            f"Goal: {goal}\nCurrent page: {url}\n\n"
            f"Steps so far (what you did -> what happened):\n{steps_so_far}\n\n"
            f"Clickable elements:\n{element_list}"
        )},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
    ])

    # The model must answer with JSON matching `Decision`, so we never parse free text. An `id` may
    # only be a number that is on screen now, so the model cannot invent one.
    schema = Decision.model_json_schema()
    ids = [e["id"] for e in elements]
    on_screen = {"type": "integer", "enum": ids}
    if ids:
        schema["$defs"]["Click"]["properties"]["id"] = on_screen
        schema["$defs"]["TypeText"]["properties"]["id"]["anyOf"] = [on_screen, {"type": "null"}]
    else:  # nothing to click on this screen
        del schema["$defs"]["Click"]
        schema["properties"]["action"]["oneOf"] = [
            ref for ref in schema["properties"]["action"]["oneOf"] if ref["$ref"] != "#/$defs/Click"
        ]
        schema["properties"]["action"]["discriminator"]["mapping"].pop("click")
        schema["$defs"]["TypeText"]["properties"]["id"]["anyOf"] = [{"type": "null"}]

    # Small models sometimes ramble or break the format, so retry up to 3 times.
    model = LLM.with_structured_output(schema, method="json_schema").with_retry(stop_after_attempt=3)
    result = await model.ainvoke([SystemMessage(content=SYSTEM_PROMPT), message])
    return Decision.model_validate(result)


@dataclass
class RunResult:
    status: str  # how the run ended: done, give_up, stuck or step_limit
    steps: int  # how many times the model was asked for an action
    url: str  # the page the agent ended on


async def run_agent(url: str, goal: str, max_steps: int = MAX_STEPS) -> RunResult:
    """Open `url` and let the model drive: observe, decide, act, until done, give up, stuck or the step limit."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    for old in OUTPUT_DIR.glob("step_*.png"):
        old.unlink()
    history: list[Step] = []
    before_url = ""  # the screen the last action was chosen on, to see what that action changed
    before_elements: list[dict] = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=HEADLESS)
        try:
            page = await browser.new_page(viewport=VIEWPORT)
            await page.goto(url, wait_until="load", timeout=TIMEOUT_MS)

            for step in range(1, max_steps + 1):
                screenshot, elements = await observe(page)

                # Now that we see the new screen, note what the last action changed.
                if history:
                    history[-1].outcome = describe_change(before_url, before_elements, page.url, elements)
                    print(f"Outcome: {history[-1].outcome}")
                    if count_repeats(history) >= REPEAT_LIMIT:
                        print(f"\nStopped: stuck, the same action changed nothing {REPEAT_LIMIT} times in a row.")
                        return RunResult("stuck", step - 1, page.url)
                before_url, before_elements = page.url, elements

                marked = draw_marks(screenshot, elements)
                (OUTPUT_DIR / f"step_{step:02d}.png").write_bytes(marked)

                decision = await decide_action(goal, page.url, marked, elements, history)
                print(f"\n--- Step {step}: {page.url}")
                print(f"Thought: {decision.thought}")
                action = decision.action.model_dump()
                if action["type"] in ("done", "give_up"):
                    print(f"Result: {action['type']}")
                    return RunResult(action["type"], step, page.url)

                # A failed action (no cursor in a field, say) is reported back to the model, not fatal.
                try:
                    result = await perform_action(page, elements, action)
                except (ValueError, PlaywrightError) as error:
                    result = f"tried to {action['type']} but it failed: {error}"
                print(f"Action: {result}")
                history.append(Step(thought=decision.thought, action=result))

            print(f"\nStopped: reached the limit of {max_steps} steps.")
            return RunResult("step_limit", max_steps, page.url)
        finally:
            await browser.close()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print('Usage: python agent.py <url> "<goal>"')
        sys.exit(1)
    asyncio.run(run_agent(sys.argv[1], sys.argv[2]))
