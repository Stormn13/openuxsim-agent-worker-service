"""Step 2.2: connect a model. It looks at the marked screenshot and decides the next action.
Step 3.1: optionally as a persona, on their own device and internet speed, who gets frustrated and
gives up as that person would.
Step 3.2: the browser uses the persona's dark mode and reduced-motion settings, every action is
timed, and the first page's look is measured (brightness, dark mode, animations).

Run it:  python agent.py https://react.dev "Find the documentation page for the useState hook"
         python agent.py https://react.dev "Find the documentation page for the useState hook" --persona margaret

Works with any OpenAI-compatible API. By default it uses a local Ollama model. To switch provider,
set MODEL_BASE_URL, MODEL_API_KEY and MODEL_NAME (for example to OpenRouter, Groq or OpenAI).
"""

import argparse
import asyncio
import base64
import os
import time
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright
from pydantic import BaseModel, Field, SecretStr

from actions import NetworkActivity, describe_wait, perform_action, settle
from appearance import measure_appearance
from capture import OUTPUT_DIR, TIMEOUT_MS, VIEWPORT, observe
from device import simulate_device
from marks import draw_marks
from memory import Step, count_repeats, describe_change, format_history
from personas import PATIENCE_LIMITS, Persona, describe_persona, load_persona

MODEL_BASE_URL = os.environ.get("MODEL_BASE_URL", "http://localhost:11434/v1")
MODEL_API_KEY = os.environ.get("MODEL_API_KEY", "ollama")  # Ollama ignores it, but the client needs one
MODEL_NAME = os.environ.get("MODEL_NAME", "qwen3-vl:4b-instruct")
MAX_STEPS = 15  # without a persona; a persona's patience sets its own limit
REPEAT_LIMIT = 4  # stop as "stuck" once the same action has changed nothing this many times in a row
FED_UP_STEPS = 2  # a persona leaves once frustration is at its limit this many steps in a row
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
Also rate your `frustration` right now, as you would really feel, based on what has happened so far:
- 0-2: going fine
- 3-4: a small annoyance, like a detour, a slow page, or having to scroll to find something
- 5-6: clearly annoyed, like a dead end, an action that did nothing, a very slow page, or not
  knowing where to go
- 7-8: very annoyed after several problems
- 9-10: fed up and about to leave the website
Most pages load in 1-3 seconds. Write your thought first: what you see, how you feel about it, and why you pick this action."""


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

    thought: str = Field(description="What you see, how you feel about it, and why you choose this action")
    frustration: int = Field(ge=0, le=10, description="How frustrated you feel right now: 0 calm, 10 about to leave")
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
    goal: str, url: str, marked_screenshot: bytes, elements: list[dict], history: list[Step],
    persona: Persona | None = None,
) -> Decision:
    """Ask the model for the next action, given the goal, the screen, what was done so far and who is browsing."""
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
    instructions = f"{describe_persona(persona)}\n\n{SYSTEM_PROMPT}" if persona else SYSTEM_PROMPT
    result = await model.ainvoke([SystemMessage(content=instructions), message])
    return Decision.model_validate(result)


@dataclass
class RunResult:
    status: str  # how the run ended: done, give_up, frustrated, stuck or step_limit
    steps: int  # how many times the model was asked for an action
    url: str  # the page the agent ended on


async def run_agent(url: str, goal: str, persona: Persona | None = None) -> RunResult:
    """Open `url` and let the model drive: observe, decide, act, until done, give up, frustrated,
    stuck or the step limit. A persona's patience sets the step limit and the frustration it quits at."""
    max_steps, quit_at = MAX_STEPS, None  # without a persona: no frustration limit
    if persona:
        limits = PATIENCE_LIMITS[persona.patience]
        max_steps, quit_at = limits["max_steps"], limits["quit_at"]
        print(f"Persona: {persona.name}, {persona.age}, tech comfort {persona.tech_comfort}, "
              f"patience {persona.patience} (quits at frustration {quit_at} or after {max_steps} steps), "
              f"{persona.device} computer, {persona.connection} internet, "
              f"{persona.theme} theme, {persona.motion} motion")
    OUTPUT_DIR.mkdir(exist_ok=True)
    for old in OUTPUT_DIR.glob("step_*.png"):
        old.unlink()
    history: list[Step] = []
    before_url = ""  # the screen the last action was chosen on, to see what that action changed
    before_elements: list[dict] = []
    fed_up = 0  # steps in a row with frustration at the persona's limit

    # The persona's computer settings that websites can read. A theme of "any" gets the usual default.
    color_scheme = "dark" if persona and persona.theme == "dark" else "light"
    reduced_motion = "reduce" if persona and persona.motion == "minimal" else "no-preference"

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=HEADLESS)
        try:
            page = await browser.new_page(
                viewport=VIEWPORT, color_scheme=color_scheme, reduced_motion=reduced_motion,
            )
            network = NetworkActivity(page)
            if persona:
                await simulate_device(page, persona.device, persona.connection)
            started = time.perf_counter()
            await page.goto(url, wait_until="commit", timeout=TIMEOUT_MS)  # settle() waits for the rest
            waited = await settle(page, network, started)  # seconds the page took after the last action
            if persona:
                first_look = await measure_appearance(page, color_scheme, reduced_motion)
                print(f"First look: {first_look}")

            for step in range(1, max_steps + 1):
                screenshot, elements = await observe(page)

                # A screenshot cannot show waiting, so say how long the page took when a person would notice.
                wait = describe_wait(waited)
                current_page = f"{page.url} ({wait})" if wait else page.url

                # Now that we see the new screen, note what the last action changed.
                if history:
                    history[-1].outcome = describe_change(before_url, before_elements, page.url, elements)
                    if wait:
                        history[-1].outcome += f" ({wait})"
                    print(f"Outcome: {history[-1].outcome}")
                    if count_repeats(history) >= REPEAT_LIMIT:
                        print(f"\nStopped: stuck, the same action changed nothing {REPEAT_LIMIT} times in a row.")
                        return RunResult("stuck", step - 1, page.url)
                before_url, before_elements = page.url, elements

                marked = draw_marks(screenshot, elements)
                (OUTPUT_DIR / f"step_{step:02d}.png").write_bytes(marked)

                decision = await decide_action(goal, current_page, marked, elements, history, persona)
                print(f"\n--- Step {step}: {current_page}")
                print(f"Thought: {decision.thought}")
                print(f"Frustration: {decision.frustration}/10")
                action = decision.action.model_dump()
                if action["type"] in ("done", "give_up"):
                    print(f"Result: {action['type']}")
                    return RunResult(action["type"], step, page.url)
                # Reaching the goal counts even when annoyed. Otherwise a persona leaves once it stays
                # fed up; one high score alone is often just the model being noisy.
                fed_up = fed_up + 1 if quit_at is not None and decision.frustration >= quit_at else 0
                if fed_up >= FED_UP_STEPS:
                    print(f"\nStopped: too frustrated (at or above {quit_at}/10 for {FED_UP_STEPS} steps), so they left.")
                    return RunResult("frustrated", step, page.url)

                # A failed action (no cursor in a field, say) is reported back to the model, not fatal.
                try:
                    result = await perform_action(page, elements, action)
                except (ValueError, PlaywrightError) as error:
                    result = f"tried to {action['type']} but it failed: {error}"
                waited = await settle(page, network)
                print(f"Action: {result}")
                history.append(Step(thought=decision.thought, action=result, frustration=decision.frustration))

            print(f"\nStopped: reached the limit of {max_steps} steps.")
            return RunResult("step_limit", max_steps, page.url)
        finally:
            await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Let a model browse a website to reach a goal.")
    parser.add_argument("url", help="where to start, e.g. https://react.dev")
    parser.add_argument("goal", help='what to achieve, e.g. "Find the useState docs"')
    parser.add_argument("--persona", help="name of a persona in personas.json, e.g. margaret")
    args = parser.parse_args()
    asyncio.run(run_agent(args.url, args.goal, load_persona(args.persona) if args.persona else None))
