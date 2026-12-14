"""Step 3.1: personas. Who is browsing: their background, how confident and patient they are,
and their visual taste. The agent acts, gets frustrated and gives up as this person would.

Personas live in personas.json. Later a Scout agent will write them for each site in the same shape.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

PERSONAS_FILE = Path(__file__).parent / "personas.json"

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
