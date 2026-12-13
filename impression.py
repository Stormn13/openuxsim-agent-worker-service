"""Step 3.3: the persona's first impression of how the site looks, before it starts on the task.

Two model calls, both with a clean screenshot (no numbered boxes, which would spoil the look):
- first_impression(): the persona rates the look against its own taste, also given what a still
  screenshot cannot show, measured in step 3.2: whether the site follows the computer's dark mode,
  what is moving, and how long the page took to load. A bad first impression makes the persona
  start the task slightly annoyed (starting_frustration).
- slop_check(): a neutral design check, with no persona, of whether the page looks like a generic
  AI-generated template. It is kept apart because a persona who dislikes a site calls it slop.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from appearance import Appearance
from model import LLM, image_part
from personas import Persona, describe_persona

CALM_FROM = 6  # a first impression this good (overall) or better starts the task calm
MAX_START_FRUSTRATION = 4  # the most a bad first impression alone can annoy someone ("a small annoyance")

THEME_TEXT = {
    "light": "You prefer light pages: dark text on a light background.",
    "dark": "You prefer dark themes: light text on a dark background.",
    "any": "You do not mind whether a page is light or dark.",
}
MOTION_TEXT = {
    "minimal": "You dislike things moving on screen, so your computer asks websites to reduce motion.",
    "moderate": "A little quick, subtle movement is fine; a lot of it distracts you.",
    "rich": "You enjoy lively animations and effects.",
}

SYSTEM_PROMPT = """You have just opened a website and see it for the first time. Before doing
anything on it, give your honest first impression of how it looks, as yourself.

You see one still screenshot. What a screenshot cannot show (movement, loading time, settings)
was measured and is listed with it.

Rate each from 0 to 10, where 10 is best for you:
- theme_fit: does the page being light or dark suit you?
- colours: do you like the colours?
- motion_fit: does the amount of movement suit you?
- clarity: is it clear and easy to scan (10), or cluttered and confusing (0)?
- overall: your overall first impression.
Be honest and use the whole scale: 5 is okay, 7 is good, and 10 is rare.

Write your first reaction first: what you notice and how it makes you feel."""

class FirstImpression(BaseModel):
    """The persona's ratings. `reaction` comes first so the model looks before it scores."""

    reaction: str = Field(description="What you notice first and how it makes you feel")
    theme_fit: int = Field(ge=0, le=10)
    colours: int = Field(ge=0, le=10)
    motion_fit: int = Field(ge=0, le=10)
    clarity: int = Field(ge=0, le=10)
    overall: int = Field(ge=0, le=10)


class SlopCheck(BaseModel):
    """The neutral design check: one yes/no per sign of a generic AI template, so the model has to
    look for each sign instead of naming the first one that comes to mind."""

    purple_gradients: bool = Field(description="purple or blue-violet gradients")
    glow: bool = Field(description="glowing shadows or blurred colour blobs")
    gradient_text: bool = Field(description="text coloured with a gradient")
    emoji_icons: bool = Field(description="emoji used as icons or labels")
    new_badges: bool = Field(description="'New ✨'-style badges")
    hype_headline: bool = Field(description="a vague hype headline, like 'Supercharge your workflow'")
    identical_cards: bool = Field(description="a row of identical feature cards")
    uppercase_labels: bool = Field(description="small uppercase letter-spaced labels")

    @property
    def signs(self) -> list[str]:
        """The signs that were seen, in words."""
        return [str(field.description) for name, field in SlopCheck.model_fields.items() if getattr(self, name)]

    @property
    def score(self) -> int:
        """0 to 10: the share of all the signs that were seen (counted, not the model's guess)."""
        return round(10 * len(self.signs) / len(SlopCheck.model_fields))


SLOP_PROMPT = f"""You are a design reviewer. Check whether this website looks like generic
AI-generated "slop": a page put together from an AI template without care.

Answer true or false for each sign. Say true only if you can point to it on this page:
{chr(10).join(f"- {name}: {field.description}" for name, field in SlopCheck.model_fields.items())}

A plain, simple or old-fashioned page is not slop: slop is the particular shiny look of AI templates."""


def describe_measurements(persona: Persona, look: Appearance, load_seconds: float) -> str:
    """Put the measured things a screenshot cannot show into words for the persona."""
    scheme = "dark" if persona.theme == "dark" else "light"
    follows = "and the site follows it" if look.follows_dark_mode else "but the site has only one look and ignores it"
    lines = [
        f"- Your computer is set to {scheme} mode, {follows}. The page looks {look.looks}.",
        f"- Animations running on the page: {look.animations} ({look.looping} repeating forever).",
    ]
    if persona.motion == "minimal" and look.respects_reduced_motion is not None:
        lines.append("- Your computer asks websites to reduce motion, and this site "
                     + ("does so." if look.respects_reduced_motion else "ignores that."))
    lines.append(f"- The page took {load_seconds:.1f} s to load (most pages take 1-3 s).")
    return "\n".join(lines)


async def first_impression(
    persona: Persona, screenshot: bytes, look: Appearance, load_seconds: float,
) -> FirstImpression:
    """Ask the persona how the page looks to them at first sight."""
    taste = f"Your taste: {persona.visual_taste}.\n{THEME_TEXT[persona.theme]}\n{MOTION_TEXT[persona.motion]}"
    message = HumanMessage(content=[
        {"type": "text", "text": f"Measured for you:\n{describe_measurements(persona, look, load_seconds)}"},
        image_part(screenshot),
    ])
    # Small models sometimes break the format, so retry up to 3 times.
    model = LLM.with_structured_output(FirstImpression, method="json_schema").with_retry(stop_after_attempt=3)
    result = await model.ainvoke([SystemMessage(content=f"{describe_persona(persona)}\n{taste}\n\n{SYSTEM_PROMPT}"), message])
    return FirstImpression.model_validate(result)


async def slop_check(screenshot: bytes) -> SlopCheck:
    """Ask, with no persona, whether the page looks like a generic AI-generated template."""
    message = HumanMessage(content=[{"type": "text", "text": "Check this page."}, image_part(screenshot)])
    model = LLM.with_structured_output(SlopCheck, method="json_schema").with_retry(stop_after_attempt=3)
    result = await model.ainvoke([SystemMessage(content=SLOP_PROMPT), message])
    return SlopCheck.model_validate(result)


def starting_frustration(impression: FirstImpression) -> int:
    """How annoyed the persona is before doing anything. A site they like on sight (6 or more
    overall) starts them calm. Below that, each point lower adds one, up to 4: disliking the look is
    a small annoyance, never a reason to leave by itself."""
    return min(MAX_START_FRUSTRATION, max(0, CALM_FROM - impression.overall))


def describe_first_impression(impression: FirstImpression) -> str:
    """The first impression as one line for the persona to remember on every step of the task."""
    return (f"Your first impression of how this site looks was {impression.overall}/10 overall, "
            f"so you started the visit at frustration {starting_frustration(impression)}/10.")


def print_impression(impression: FirstImpression, slop: SlopCheck) -> None:
    """Show a first impression and the slop check on the console."""
    print(f"First impression: {impression.reaction}")
    print(f"  theme fit {impression.theme_fit}/10, colours {impression.colours}/10, "
          f"motion {impression.motion_fit}/10, clarity {impression.clarity}/10, overall {impression.overall}/10")
    print(f"  AI slop {slop.score}/10 ({len(slop.signs)} of {len(SlopCheck.model_fields)} signs)"
          + (f": {', '.join(slop.signs)}" if slop.signs else ""))
