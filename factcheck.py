"""Step 4.1: keep a record of what was on screen at every step, so that what the persona says about
the site afterwards can be checked against it.

The model sometimes says things about a site that are not true. One review complained that
docs.python.org had no search bar, while a "Quick search" box was on screen at step 1. A report
should not blame the site for the model's own mistakes, so claims will be checked against this
record (step 4.2).

The record holds the clickable elements only (what marks.py finds), written the way the model was
shown them: '[7] input:search "Quick search"'. The number matches the box on that step's
screenshot (output/step_01.png for step 1). Plain text and headings are not in it.

Step 4.2: check the review's claims. A neutral model call, with no persona, picks out what the review
says the site lacks or hides ("there was no search bar"), each with the words its label would
contain ("search"). Code then looks for those words in the record. Found means it was on screen
after all. Not found is not proof that the site lacks it: the record has only the clickable things
in view at each step, so plain text, and anything further down that was never scrolled to, are not
in it.
"""

import re

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from model import LLM
from review import FinalReview

MAX_SEEN = 3  # the first few places a claimed-missing thing was seen are enough to show it was there
MAX_WORDS = 3  # words looked for per claim
# Words that prove nothing when found: ones that match almost anything on a page ("button" even matches
# every button, as an element's kind is part of its line in the record), names for kinds of things
# that labels rarely say ("search bar" is usually labelled just "Search"), and filler. Words shorter
# than 3 letters are left out too: "to" would match "Top" and "Tools".
VAGUE_WORDS = {
    "link", "links", "button", "buttons", "page", "pages", "section", "sections", "site", "website",
    "bar", "box", "field", "icon", "area", "option", "options", "the", "and", "for", "any", "with",
}

# Temperature 0: picking claims out of a text is not creative work, and this way the same review
# always gives the same claims. (Tried on test reviews: the usual temperature missed claims now and then.)
CHECKER = LLM.model_copy(update={"temperature": 0})
# A sentence saying something is missing always says so with one of these: "no search bar", "could
# not find", "couldn't find", "without a menu", "is missing", "lacks". Both kinds of apostrophe count.
NEGATIVE = re.compile(r"\b(no|not|never|none|nowhere|without|missing|lacks?|lacking)\b|n['’]t\b", re.IGNORECASE)

CLAIMS_PROMPT = """You read a visitor's review of a website. List every claim in it that the website
lacks something, or that the visitor could not find something on it: a search box, a menu, a link,
a button, a page or a piece of information.

For each claim, give 1 to 3 single words to look for: words that would be on that thing's label if
it were on the page. Each is one word, and finding any one of them counts. For example:
- a search box: ["search"]
- a link to the help pages: ["help", "support"]
- a way to change the language: ["language"]
Do not use general words like "link", "button", "bar", "box" or "page".

Only list what the review says is NOT there or could NOT be found. A sentence that only mentions
something the visitor saw, clicked or wanted is not a claim, and neither is saying they did not reach
their goal without naming a thing that was missing. Opinions about how the site looks or how fast it
is are not claims of this kind either, nor is the visitor saying they made a mistake. If the review
has no such claims, give an empty list.

For each claim, quote the review's own words first."""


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


class Claim(BaseModel):
    """Something the review says the site lacks or hides, and how to look for it. The quote comes
    first: pointing to the review's own words before naming the claim made a small model miss far
    fewer claims."""

    quote: str = Field(description="The words in the review that say something is missing or could not be found")
    missing: str = Field(description="What is missing or could not be found, in a few words")
    look_for: list[str] = Field(description="1 to 3 single words that would be on its label if it were on the page")


class Claims(BaseModel):
    claims: list[Claim]


async def extract_claims(review: FinalReview) -> list[Claim]:
    """Ask, with no persona, what the review says the site lacks or hides."""
    message = HumanMessage(content=f"Review:\n{review.summary}\n\nBiggest problem: {review.biggest_problem}")
    model = CHECKER.with_structured_output(Claims, method="json_schema").with_retry(stop_after_attempt=3)
    result = await model.ainvoke([SystemMessage(content=CLAIMS_PROMPT), message])
    # The model sometimes lists a sentence that only mentions something ("I started by clicking
    # 'Library reference'"), so a claim whose quote says nothing is missing is dropped.
    return [claim for claim in Claims.model_validate(result).claims if NEGATIVE.search(claim.quote)]


def search_words(look_for: list[str]) -> list[str]:
    """The words worth looking for. The model is asked for single words but sometimes gives a phrase
    ("search bar"), so phrases are split, and vague and short words are left out."""
    words = [word.strip('.,"\'') for phrase in look_for for word in phrase.split()]
    useful = [word for word in words if len(word) >= 3 and word.lower() not in VAGUE_WORDS]
    return list(dict.fromkeys(useful))[:MAX_WORDS]  # dict.fromkeys drops repeats and keeps the order


def check_claims(claims: list[Claim], screens: list[dict]) -> list[dict]:
    """Look for each claimed-missing thing in the record. `seen` lists the first places it was found,
    so an empty `seen` means it was not on screen. A claim left with no words to look for (all of
    them vague) could not be checked, which shows as an empty `look_for`. A claim made twice, say in
    the summary and again as the biggest problem, is kept once."""
    checked = []
    looked_for = set()  # the words of the claims kept so far, to notice one made again
    for claim in claims:
        words = search_words(claim.look_for)
        key = frozenset(word.lower() for word in words)
        if words and key in looked_for:
            continue
        looked_for.add(key)
        seen = find_on_screen(screens, words)[:MAX_SEEN] if words else []
        checked.append({"quote": claim.quote, "missing": claim.missing, "look_for": words, "seen": seen})
    return checked


def print_claims(checked: list[dict]) -> None:
    """Show the checked claims on the console."""
    if not checked:
        print("\nClaims: the review does not say the site lacks anything.")
    for claim in checked:
        if claim["seen"]:
            verdict = f"it was on screen, e.g. {claim['seen'][0]}"
        elif claim["look_for"]:
            verdict = f"not seen on screen (looked for: {', '.join(claim['look_for'])})"
        else:
            verdict = "could not be checked (no words to look for)"
        print(f'\nSaid to be missing: {claim["missing"]} ("{claim["quote"]}"): {verdict}')
