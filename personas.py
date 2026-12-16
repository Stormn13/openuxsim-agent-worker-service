"""Step 3.1: personas. Who is browsing: their background, how confident and patient they are,
and their visual taste. The agent acts, gets frustrated and gives up as this person would.

Personas live in personas.json. Step 6.6: the model writes personas for an audience when asked
(generate_personas), and the command line prints them as JSON for the dashboard.

Run it:  python personas.py "Small-business owners new to online banking" --count 3
"""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from model import make_llm

PERSONAS_FILE = Path(__file__).parent / "personas.json"
MAX_PERSONAS = 8  # same limit as the dashboard and the run orchestrator
GENERATION_TOKENS = 4000  # room for a whole cohort of personas, not just one short answer

GENERATION_PROMPT = """You are a UX researcher choosing the people who will test a website.
Write exactly {count} personas: realistic individuals who belong to the audience you are given.

Make them clearly different from one another: vary their age, background, habits, tech comfort,
patience, computer speed, internet speed, light or dark mode, animation preference and visual taste.
Give them everyday names and make each one a whole person, not a stereotype.
Fill in every field, choosing only the options the schema lists."""

# How patience shows up in a run: the frustration (0-10) at which the person quits, and how many
# steps they will try at most.
PATIENCE_LIMITS = {
    "low": {"quit_at": 6, "max_steps": 8},
    "medium": {"quit_at": 8, "max_steps": 12},
    "high": {"quit_at": 9, "max_steps": 20},
}

TECH_COMFORT_TEXT = {
    "low": "You are not confident with technology. Icons without words confuse you, you do not know "
           "website habits like menu icons made of three lines, and you prefer clear text links to searching.",
    "medium": "You are comfortable with everyday websites, but technical words and unusual layouts slow you down.",
    "high": "You are very comfortable with technology. You use search and shortcuts and know common "
            "website patterns.",
}

PATIENCE_TEXT = {
    "low": "You are impatient: slow pages, clutter and detours annoy you quickly.",
    "medium": "You are reasonably patient, but dead ends and repeated detours annoy you.",
    "high": "You are patient and happy to look around, but you still notice when something is harder "
            "than it should be.",
}


class Persona(BaseModel):
    name: str
    age: int
    background: str
    tech_comfort: Literal["low", "medium", "high"]
    patience: Literal["low", "medium", "high"]
    habits: str
    device: Literal["fast", "average", "slow"]  # how quick their computer is (see device.py)
    connection: Literal["fast", "average", "slow"]  # how quick their internet is (see device.py)
    theme: Literal["light", "dark", "any"]  # used from step 3.2: the browser is set to this mode
    motion: Literal["minimal", "moderate", "rich"]  # used from step 3.2: "minimal" turns on reduce-motion
    visual_taste: str  # used from step 3.3, when the persona rates how the site looks


class Cohort(BaseModel):
    """The model's answer for generate_personas: the whole group of personas at once."""

    personas: list[Persona] = Field(min_length=1, max_length=MAX_PERSONAS, description="The personas, all different")


def load_persona(name: str) -> Persona:
    """Find a persona in personas.json by name (any capitalisation)."""
    for data in json.loads(PERSONAS_FILE.read_text(encoding="utf-8")):
        if data["name"].lower() == name.lower():
            return Persona.model_validate(data)
    raise ValueError(f'No persona called "{name}" in {PERSONAS_FILE.name}')


def read_persona_file(path: Path) -> Persona:
    """Step 6.1: read a persona from a JSON file of its own, such as one made in the dashboard. It has
    the same fields as an entry in personas.json, and is checked the same way."""
    return Persona.model_validate_json(path.read_text(encoding="utf-8"))


def describe_persona(persona: Persona) -> str:
    """Write the persona as instructions for the model: who it is and how it behaves online."""
    return (
        f"You are {persona.name}, {persona.age}. {persona.background}.\n"
        f"How you use websites: {persona.habits}.\n"
        f"{TECH_COMFORT_TEXT[persona.tech_comfort]}\n"
        f"{PATIENCE_TEXT[persona.patience]}\n"
        "Stay in character: act as this person would, even where an expert would act differently."
    )


async def generate_personas(audience: str, count: int) -> list[Persona]:
    """Step 6.6: ask the model for `count` personas who represent `audience` (who the website is for).
    The model answers with the whole cohort, checked against Persona, so a broken answer is retried
    rather than passed on. If it writes fewer than asked, the shorter list is returned as it is."""
    model = make_llm(GENERATION_TOKENS).with_structured_output(Cohort, method="json_schema")
    result = await model.with_retry(stop_after_attempt=3).ainvoke([
        SystemMessage(content=GENERATION_PROMPT.format(count=count)),
        HumanMessage(content=f"Who the website is for:\n{audience}"),
    ])
    return Cohort.model_validate(result).personas[:count]


def main() -> None:
    """Step 6.6: command-line wrapper. Print `count` personas for an audience as a JSON list, so the
    run orchestrator (or any other program) can hand them to the dashboard."""
    parser = argparse.ArgumentParser(description="Make personas for an audience of a website.")
    parser.add_argument("audience", help='who the website is for, e.g. "Small-business owners new to online banking"')
    parser.add_argument("--count", type=int, default=3, help="how many personas to make (default: 3)")
    args = parser.parse_args()
    count = max(1, min(args.count, MAX_PERSONAS))
    personas = asyncio.run(generate_personas(args.audience, count))
    print(json.dumps([persona.model_dump() for persona in personas], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
