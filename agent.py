"""Step 2.2: connect a model. It looks at the marked screenshot and decides the next action.
Step 3.1: optionally as a persona, on their own device and internet speed, who gets frustrated and
gives up as that person would.
Step 3.2: the browser uses the persona's dark mode and reduced-motion settings, every action is
timed, and the first page's look is measured (brightness, dark mode, animations).
Step 3.3: before starting, the persona gives its first impression of how the site looks, and a bad
one makes it start the task slightly annoyed.
Step 3.4: afterwards the persona reviews the whole visit, and the run is saved to output/report.json.
Step 4.1: what was on screen at every step is kept in the report, to check the persona's claims against.
Step 4.2: what the review says the site lacks is looked for in that record.
Step 4.3: the report lists the problems found, each put down to the site, the agent or unclear.
Step 6.1: another program can run it: --out says where this run's files go, and --persona-file gives
a persona of its own as JSON (such as one made in the dashboard).

Run it:  python agent.py https://react.dev "Find the documentation page for the useState hook"
         python agent.py https://react.dev "Find the documentation page for the useState hook" --persona margaret
         python agent.py https://react.dev "Find the useState docs" --persona-file tom.json --out runs/7/tom

The model is set up in model.py (any OpenAI-compatible API; a local Ollama model by default).
"""

import argparse
import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright
from pydantic import BaseModel, Field

from actions import NetworkActivity, describe_wait, perform_action, settle
from appearance import measure_appearance
from capture import OUTPUT_DIR, TIMEOUT_MS, VIEWPORT, observe
from device import simulate_device
from factcheck import check_claims, extract_claims, print_claims, record_screen
from impression import describe_first_impression, first_impression, print_impression, slop_check
from marks import draw_marks
from memory import Step, count_repeats, describe_change, format_history
from model import LLM, image_part
from personas import PATIENCE_LIMITS, Persona, describe_persona, load_persona, read_persona_file
from problems import print_problems
from review import REPORT_NAME, final_review, measure_visit, print_review, save_report

MAX_STEPS = 15  # without a persona; a persona's patience sets its own limit
REPEAT_LIMIT = 4  # stop as "stuck" once the same action has changed nothing this many times in a row
FED_UP_STEPS = 2  # a persona leaves once frustration is at its limit this many steps in a row
HEADLESS = True  # set to False to watch the browser window while the agent works
FINAL_ACTIONS = {  # how the last step is written in the diary and the report, by how the run ended
    "done": "said the goal was reached",
    "give_up": "gave up",
    "frustrated": "left the website, too frustrated",
}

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


async def decide_action(
    goal: str, url: str, marked_screenshot: bytes, elements: list[dict], history: list[Step],
    persona: Persona | None = None, first_feeling: str = "",
) -> Decision:
    """Ask the model for the next action, given the goal, the screen, what was done so far and who is
    browsing. `first_feeling` is the persona's first impression in one line (empty without one)."""
    element_list = "\n".join(f'[{e["id"]}] {e["kind"]} "{e["text"]}"' for e in elements) or "(none)"
    steps_so_far = format_history(history)
    mood = f"{first_feeling}\n" if first_feeling else ""

    message = HumanMessage(content=[
        {"type": "text", "text": (
            f"Goal: {goal}\nCurrent page: {url}\n\n{mood}"
            f"Steps so far (what you did -> what happened):\n{steps_so_far}\n\n"
            f"Clickable elements:\n{element_list}"
        )},
        image_part(marked_screenshot),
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

    # Small models sometimes ramble, hit the token limit or break the format, so retry up to 3 times.
    model = LLM.with_structured_output(schema, method="json_schema")
    instructions = f"{describe_persona(persona)}\n\n{SYSTEM_PROMPT}" if persona else SYSTEM_PROMPT
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            result = await model.ainvoke([SystemMessage(content=instructions), message])
            return Decision.model_validate(result)
        except Exception as error:
            last_error = error
            print(f"\nThe model did not give a usable action (try {attempt + 1} of 3): {error!r}")
    raise RuntimeError(f"The model did not give a usable action: {last_error}") from last_error


@dataclass
class RunResult:
    status: str  # how the run ended: done, give_up, frustrated, stuck or step_limit
    steps: int  # how many times the model was asked for an action
    url: str  # the page the agent ended on


async def run_agent(url: str, goal: str, persona: Persona | None = None, out_dir: Path = OUTPUT_DIR) -> RunResult:
    """Open `url` and let the model drive: observe, decide, act, until done, give up, frustrated,
    stuck or the step limit. A persona's patience sets the step limit and the frustration it quits at.
    Afterwards a persona reviews the visit, and everything is saved to `out_dir`: a screenshot of
    each step and report.json."""
    run_started = time.perf_counter()
    max_steps, quit_at = MAX_STEPS, None  # without a persona: no frustration limit
    if persona:
        limits = PATIENCE_LIMITS[persona.patience]
        max_steps, quit_at = limits["max_steps"], limits["quit_at"]
        print(f"Persona: {persona.name}, {persona.age}, tech comfort {persona.tech_comfort}, "
              f"patience {persona.patience} (quits at frustration {quit_at} or after {max_steps} steps), "
              f"{persona.device} computer, {persona.connection} internet, "
              f"{persona.theme} theme, {persona.motion} motion")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("step_*.png"):  # from an earlier run into the same folder
        old.unlink()
    history: list[Step] = []
    screens: list[dict] = []  # what was on screen at each step, to check the persona's claims against
    before_url = ""  # the screen the last action was chosen on, to see what that action changed
    before_elements: list[dict] = []
    fed_up = 0  # steps in a row with frustration at the persona's limit
    status = "step_limit"  # how the run ended; the loop changes it when it ends early
    first_look = impression = slop = None  # what the persona thought at first sight
    first_feeling = ""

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
            first_load = waited
            if persona:
                first_look = await measure_appearance(page, color_scheme, reduced_motion)
                print(f"First look: {first_look}")
                clean_screenshot = await page.screenshot()
                impression = await first_impression(persona, clean_screenshot, first_look, waited)
                slop = await slop_check(clean_screenshot)
                print_impression(impression, slop)
                first_feeling = describe_first_impression(impression)
                print(first_feeling)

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
                        status = "stuck"
                        break
                before_url, before_elements = page.url, elements
                screens.append(record_screen(step, page.url, elements))

                marked = draw_marks(screenshot, elements)
                (out_dir / f"step_{step:02d}.png").write_bytes(marked)

                decision = await decide_action(goal, current_page, marked, elements, history, persona, first_feeling)
                print(f"\n--- Step {step}: {current_page}")
                print(f"Thought: {decision.thought}")
                print(f"Frustration: {decision.frustration}/10")
                action = decision.action.model_dump()
                # Reaching the goal counts even when annoyed. Otherwise a persona leaves once it stays
                # fed up; one high score alone is often just the model being noisy.
                fed_up = fed_up + 1 if quit_at is not None and decision.frustration >= quit_at else 0
                ending = action["type"] if action["type"] in ("done", "give_up") else None
                if not ending and fed_up >= FED_UP_STEPS:
                    print(f"\nStopped: too frustrated (at or above {quit_at}/10 for {FED_UP_STEPS} steps), so they left.")
                    ending = "frustrated"
                if ending:
                    print(f"Result: {ending}")
                    status = ending
                    history.append(Step(thought=decision.thought, action=FINAL_ACTIONS[ending],
                                        frustration=decision.frustration, url=page.url))
                    break

                # A failed action (no cursor in a field, say) is reported back to the model, not fatal.
                try:
                    result = await perform_action(page, elements, action)
                except (ValueError, PlaywrightError) as error:
                    result = f"tried to {action['type']} but it failed: {error}"
                waited = await settle(page, network)
                print(f"Action: {result}")
                history.append(Step(thought=decision.thought, action=result, frustration=decision.frustration,
                                    url=before_url, wait_seconds=round(waited, 1)))
            else:
                print(f"\nStopped: reached the limit of {max_steps} steps.")
            final_url = page.url
        finally:
            await browser.close()

    # Looking back on the visit needs no browser. A failed review should not lose the rest of the report.
    visit = measure_visit(history, first_load)
    review = None
    if persona:
        try:
            review = await final_review(persona, goal, status, history, visit, first_feeling)
            print_review(review)
        except Exception as error:
            print(f"\nThe review failed: {error!r}")
    claims = None
    if review:
        try:
            claims = check_claims(await extract_claims(review), screens)
            print_claims(claims)
        except Exception as error:
            print(f"\nChecking the review's claims failed: {error!r}")
    report = save_report(
        url=url, goal=goal, persona=persona, status=status, final_url=final_url,
        run_seconds=time.perf_counter() - run_started, visit=visit, history=history, screens=screens,
        first_look=first_look, impression=impression, slop=slop, review=review, claims=claims, out_dir=out_dir,
    )
    print_problems(report["problems"])
    print(f"Report saved to {out_dir / REPORT_NAME}")
    return RunResult(status, len(history), final_url)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Let a model browse a website to reach a goal.")
    parser.add_argument("url", help="where to start, e.g. https://react.dev")
    parser.add_argument("goal", help='what to achieve, e.g. "Find the useState docs"')
    who = parser.add_mutually_exclusive_group()  # one persona, by either name or file, or none
    who.add_argument("--persona", help="name of a persona in personas.json, e.g. margaret")
    who.add_argument("--persona-file", type=Path, help="a persona of its own, as a JSON file")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR, help="folder for this run's files (default: output)")
    args = parser.parse_args()
    if args.persona_file:
        chosen = read_persona_file(args.persona_file)
    else:
        chosen = load_persona(args.persona) if args.persona else None
    asyncio.run(run_agent(args.url, args.goal, chosen, args.out))
