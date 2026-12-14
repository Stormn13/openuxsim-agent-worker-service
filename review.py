"""Step 3.4: after the visit, the persona looks back on it and rates it, and everything the run found
is saved to output/report.json.

The review is text only: what the persona did step by step and how it felt, how the visit ended,
and what was measured. The model cannot feel time pass between its calls, so the time spent waiting
for pages is given to it as numbers, as are the actions that changed nothing and the times it went back.
"""

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from appearance import Appearance
from capture import OUTPUT_DIR
from impression import FirstImpression, SlopCheck, starting_frustration
from memory import NO_CHANGE, Step
from model import LLM, MODEL_NAME
from personas import Persona, describe_persona
from problems import find_problems

REPORT_NAME = "report.json"  # written into the run's output folder
REVIEW_THOUGHT_CHARS = 150  # each step's thought is cut to this, so a long visit still fits the prompt

ENDINGS = {
    "done": "You reached your goal.",
    "give_up": "You gave up: you could not see a way to reach your goal.",
    "frustrated": "You left the website because it frustrated you too much.",
    "stuck": "You got stuck: you kept doing the same thing and nothing changed.",
    "step_limit": "You stopped without reaching your goal, after trying for as long as you were willing to.",
}

SYSTEM_PROMPT = """You have just finished a visit to a website. Look back on the whole visit and
review it honestly, as yourself.

Rate each from 0 to 10, where 10 is best:
- ease: how easy was it to find your way to your goal?
- speed: did the visit feel quick (10) or slow (0)? Count both waiting for pages and the number of steps.
- simplicity: did it take only the steps it should have (10), or was it more complicated than needed (0)?
- overall: your overall opinion of the visit.
Be honest and use the whole scale: 5 is okay, 7 is good, and 10 is rare.
Also say whether you would come back to this website.

Write your summary first: how the visit went, in your own words."""


class FinalReview(BaseModel):
    """The persona's look back. The words come first so the model thinks before it scores."""

    summary: str = Field(description="How the visit went, in your own words")
    biggest_problem: str = Field(description="The one thing that made it hardest, or 'nothing'")
    ease: int = Field(ge=0, le=10)
    speed: int = Field(ge=0, le=10)
    simplicity: int = Field(ge=0, le=10)
    overall: int = Field(ge=0, le=10)
    would_return: bool = Field(description="Would you come back to this website?")


@dataclass
class Visit:
    """What was measured over the whole visit, rather than asked of the model."""

    steps: int  # how many times the model was asked what to do
    changed_nothing: int  # actions after which the screen stayed the same
    went_back: int  # times the persona used Back
    first_load_seconds: float  # how long the first page took
    waiting_seconds: float  # all the time spent waiting for pages, the first one included
    slowest_wait_seconds: float  # the longest single wait


def measure_visit(history: list[Step], first_load: float) -> Visit:
    """Count up the visit from the steps taken."""
    waits = [first_load] + [step.wait_seconds for step in history]
    return Visit(
        steps=len(history),
        changed_nothing=sum(step.outcome.startswith(NO_CHANGE) for step in history),
        went_back=sum(step.action == "went back" for step in history),
        first_load_seconds=round(first_load, 1),
        waiting_seconds=round(sum(waits), 1),
        slowest_wait_seconds=round(max(waits), 1),
    )


def describe_visit(goal: str, status: str, history: list[Step], visit: Visit, first_feeling: str) -> str:
    """The whole visit in words, for the persona to look back on."""
    steps = "\n".join(
        f"{number}. {step.action}" + (f" -> {step.outcome}" if step.outcome else "")
        + f"\n   (you thought: {step.thought[:REVIEW_THOUGHT_CHARS]}; frustration {step.frustration}/10)"
        for number, step in enumerate(history, start=1)
    ) or "none"
    return (
        f"Your goal was: {goal}\n{first_feeling}\n\n"
        f"What you did, step by step (action -> what happened):\n{steps}\n\n"
        f"How it ended: {ENDINGS[status]}\n\n"
        "Measured during your visit:\n"
        f"- {visit.steps} steps. After {visit.changed_nothing} of your actions nothing changed, "
        f"and you went back {visit.went_back} times.\n"
        f"- You spent {visit.waiting_seconds:.1f} s waiting for pages in total. The first page took "
        f"{visit.first_load_seconds:.1f} s and the slowest {visit.slowest_wait_seconds:.1f} s "
        "(most pages take 1-3 s)."
    )


async def final_review(
    persona: Persona, goal: str, status: str, history: list[Step], visit: Visit, first_feeling: str,
) -> FinalReview:
    """Ask the persona to look back on the whole visit and rate it."""
    message = HumanMessage(content=describe_visit(goal, status, history, visit, first_feeling))
    # Small models sometimes break the format, so retry up to 3 times.
    model = LLM.with_structured_output(FinalReview, method="json_schema").with_retry(stop_after_attempt=3)
    result = await model.ainvoke([SystemMessage(content=f"{describe_persona(persona)}\n\n{SYSTEM_PROMPT}"), message])
    return FinalReview.model_validate(result)


def print_review(review: FinalReview) -> None:
    """Show the review on the console."""
    print(f"\nReview: {review.summary}")
    print(f"  biggest problem: {review.biggest_problem}")
    print(f"  ease {review.ease}/10, speed {review.speed}/10, simplicity {review.simplicity}/10, "
          f"overall {review.overall}/10, would come back: {'yes' if review.would_return else 'no'}")


def save_report(
    *, url: str, goal: str, persona: Persona | None, status: str, final_url: str, run_seconds: float,
    visit: Visit, history: list[Step], screens: list[dict], first_look: Appearance | None = None,
    impression: FirstImpression | None = None, slop: SlopCheck | None = None, review: FinalReview | None = None,
    claims: list[dict] | None = None, out_dir: Path = OUTPUT_DIR,
) -> dict:
    """Write everything the run found to report.json in `out_dir`, and return it. The parts that need
    a persona are null without one."""
    report = {
        "url": url,
        "goal": goal,
        "persona": persona.model_dump() if persona else None,
        "model": MODEL_NAME,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "run_seconds": round(run_seconds),  # wall-clock time, including the model's thinking time
        "result": {"status": status, "final_url": final_url},
        "measured": {**asdict(visit), "first_look": asdict(first_look) if first_look else None},
        "first_impression": (
            {**impression.model_dump(), "starting_frustration": starting_frustration(impression)}
            if impression else None
        ),
        "slop_check": {"score": slop.score, "signs": slop.signs} if slop else None,
        "steps": [{"step": number, **asdict(step)} for number, step in enumerate(history, start=1)],
        "review": review.model_dump() if review else None,
        "claims": claims,  # what the review says the site lacks, and whether it was on screen (step 4.2)
    }
    report["problems"] = find_problems(report)  # step 4.3: worked out from everything above
    report["screens"] = screens  # what was on screen at each step (step 4.1); last, because it is long
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / REPORT_NAME).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
