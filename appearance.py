"""Step 3.2: how the page looks, measured instead of asked: how bright it is, whether it follows the
computer's dark-mode setting, and how much is moving.

The model only ever sees still screenshots, so it cannot judge motion or compare settings. These
numbers are measured in the browser, and in step 3.3 the persona gets them when it rates the site.
"""

from dataclasses import dataclass
from io import BytesIO
from typing import Literal

from PIL import Image, ImageStat
from playwright.async_api import Page

SWITCH_MS = 600  # after flipping a setting, give the page time to restyle (many fade between themes)
THEME_CHANGE = 0.15  # brightness must change at least this much between light and dark mode to count
DARK_BELOW, LIGHT_ABOVE = 0.4, 0.6  # average brightness below/above which a page looks dark/light

# Animations running right now (CSS animations and transitions, and ones started from scripts), and
# how many of them loop forever. Motion drawn on a <canvas> or by moving things from scripts is not seen.
ANIMATIONS_JS = """() => {
  const running = document.getAnimations().filter((a) => a.playState === "running");
  const looping = running.filter((a) => a.effect && a.effect.getComputedTiming().iterations === Infinity);
  return [running.length, looping.length];
}"""


@dataclass
class Appearance:
    brightness: float  # average brightness of the screen as the persona sees it: 0 black, 1 white
    looks: str  # "dark", "light" or "mixed"
    follows_dark_mode: bool  # does the site turn dark when the computer is set to dark mode?
    animations: int  # animations running as the persona sees the page
    looping: int  # of those, how many repeat forever
    respects_reduced_motion: bool | None  # fewer animations with "reduce motion" on? None: nothing moves


def brightness(screenshot: bytes) -> float:
    """How bright a screenshot is on average, from 0 (all black) to 1 (all white)."""
    return ImageStat.Stat(Image.open(BytesIO(screenshot)).convert("L")).mean[0] / 255


async def measure_appearance(
    page: Page, color_scheme: Literal["light", "dark"], reduced_motion: Literal["reduce", "no-preference"],
) -> Appearance:
    """Measure the page as the persona sees it, then briefly flip dark mode and reduced motion to see
    whether the site follows them. `color_scheme` and `reduced_motion` are the persona's own
    settings, which the page is left on afterwards."""
    shown = brightness(await page.screenshot())
    animations, looping = await page.evaluate(ANIMATIONS_JS)

    themed = {}
    for scheme in ("light", "dark"):
        await page.emulate_media(color_scheme=scheme)
        await page.wait_for_timeout(SWITCH_MS)
        themed[scheme] = brightness(await page.screenshot())
    moving = {}
    for motion in ("no-preference", "reduce"):
        await page.emulate_media(reduced_motion=motion)
        await page.wait_for_timeout(SWITCH_MS)
        moving[motion] = (await page.evaluate(ANIMATIONS_JS))[0]
    await page.emulate_media(color_scheme=color_scheme, reduced_motion=reduced_motion)
    await page.wait_for_timeout(SWITCH_MS)

    return Appearance(
        brightness=round(shown, 2),
        looks="dark" if shown < DARK_BELOW else "light" if shown > LIGHT_ABOVE else "mixed",
        follows_dark_mode=themed["light"] - themed["dark"] >= THEME_CHANGE,
        animations=animations,
        looping=looping,
        respects_reduced_motion=None if moving["no-preference"] == 0 else moving["reduce"] < moving["no-preference"],
    )
