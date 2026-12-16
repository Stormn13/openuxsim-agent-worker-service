"""Step 6.7: one paragraph about a whole panel run, written from the reports of its personas' visits.

The run orchestrator sends the reports of a run's finished visits (a JSON list, on standard input or
in a file) and prints the paragraph back. The paragraph is kept with the run and shown above the
personas' own visits in the dashboard.

Run it:  python summary.py < visits.json
         python summary.py visits.json
"""

import argparse
import asyncio
import json
import sys

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from model import LLM

SYSTEM_PROMPT = """You are a UX researcher writing a short summary for the owner of a website,
after a panel of personas visited it. You are given each persona's report.

Write one paragraph of 4 to 6 sentences:
- whether people reached the goal, and what the visit was like overall
- the problems that came up most, or cost people the most
- how the personas differed from one another

Use only what the reports say: do not invent problems or details that are not in them.
Write in plain, direct language. No bullet points, headings or scores list."""


class RunSummary(BaseModel):
    """The model's answer: the one paragraph about the whole run."""

    summary: str = Field(
        description="One paragraph about the whole run: what worked, where personas struggled, how they differed"
    )


async def summarize_visits(visits: list[dict]) -> str:
    """Step 6.7: ask the model for one paragraph about the whole run, from its visits' reports (each
    a report.json as the worker wrote it). The reports are first put in words a model reads easily:
    who each persona was, how their visit ended, their review and the problems found, without the
    step-by-step trace and screen record, which would only be noise here."""
    first = visits[0]
    blocks = []
    for visit in visits:
        persona = visit.get("persona")
        who = (
            f'{persona["name"]}, {persona["age"]} (tech comfort {persona["tech_comfort"]}, '
            f'patience {persona["patience"]})'
            if persona else "No persona"
        )
        review = visit.get("review")
        review_text = (
            f'Review {review["overall"]}/10 overall (ease {review["ease"]}, speed {review["speed"]}, '
            f'simplicity {review["simplicity"]}; would return: {"yes" if review["would_return"] else "no"}). '
            f'Biggest problem: {review["biggest_problem"]}. In their words: {review["summary"]}'
            if review else "No review (the agent ran without a persona)."
        )
        impression = visit.get("first_impression")
        look = f' First impression: {impression["overall"]}/10, "{impression["reaction"]}".' if impression else ""
        measured = visit["measured"]
        problems = "\n".join(
            f'  - [{problem["cause"]}] {problem["problem"]} ({problem["evidence"]})'
            for problem in visit.get("problems") or []
        ) or "  - none"
        blocks.append(
            f'{who}: ended {visit["result"]["status"]} at {visit["result"]["final_url"]} after '
            f'{measured["steps"]} steps ({measured["waiting_seconds"]} s waiting for pages).{look}\n'
            f'  {review_text}\n  Problems found:\n{problems}'
        )

    message = HumanMessage(content=(
        f'Website: {first["url"]}\nGoal: {first["goal"]}\nPersonas who visited: {len(visits)}\n\n'
        + "\n\n".join(blocks)
    ))
    # Small models sometimes break the format, so retry up to 3 times.
    model = LLM.with_structured_output(RunSummary, method="json_schema").with_retry(stop_after_attempt=3)
    result = await model.ainvoke([SystemMessage(content=SYSTEM_PROMPT), message])
    return RunSummary.model_validate(result).summary


def main() -> None:
    """Step 6.7: command-line wrapper. Read the visits' reports as a JSON list (from a file named on
    the command line, or standard input) and print the one-paragraph summary."""
    parser = argparse.ArgumentParser(description="Write one paragraph about a whole run from its visits' reports.")
    parser.add_argument(
        "visits", nargs="?", type=argparse.FileType("r", encoding="utf-8"), default=sys.stdin,
        help="JSON file of the reports (default: standard input)",
    )
    args = parser.parse_args()
    reports = json.load(args.visits)
    if not isinstance(reports, list) or not reports:
        raise SystemExit("Expected a JSON list of visit reports.")
    print(asyncio.run(summarize_visits(reports)))


if __name__ == "__main__":
    main()
