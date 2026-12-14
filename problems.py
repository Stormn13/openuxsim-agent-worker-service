"""Step 4.3: the problems a run found, each put down to its cause: the site, the agent (the model
playing the persona) or unclear. A report should tell a site's owner what to fix, without blaming the
site for the model's own mistakes.

Everything here is worked out by code from what the report already holds: the checked claims (step
4.2), what each step did and what happened after, and what was measured. No model is asked, so the same
report always gives the same problems. Each problem says why: its `evidence`.

Not caught yet, because they need judgement rather than a rule: an agent that reached the goal page
but did not say so, and one that did not browse the way its persona would (a persona who "uses
search first" scrolling past the search box).
"""

from memory import NO_CHANGE

SLOW_SECONDS = 3.0  # the persona is told most pages take 1-3 s, so a longer wait is slow
CAUSE_ORDER = {"site": 0, "unclear": 1, "agent": 2}  # what a site's owner should look at first


def problem(cause: str, what: str, evidence: str) -> dict:
    return {"cause": cause, "problem": what, "evidence": evidence}


def claim_problems(claims: list[dict]) -> list[dict]:
    """A claim that something is missing is the agent's mistake when it was on screen. When it was not
    seen, it is unclear: the site may lack it, or it was plain text or further down the page."""
    problems = []
    for claim in claims:
        if claim["seen"]:
            problems.append(problem("agent", f"Said {claim['missing']} was missing, but it was on screen",
                                    claim["seen"][0]))
        elif claim["look_for"]:
            problems.append(problem("unclear", f"Said {claim['missing']} was missing, and it was not seen on screen",
                                    f'"{claim["quote"]}"; looked for: {", ".join(claim["look_for"])}'))
    return problems


def step_problems(steps: list[dict]) -> list[dict]:
    """Actions that failed, or that changed nothing. The same action repeated is one problem."""
    problems: dict[tuple[str, str], list[int]] = {}  # (cause, action) -> the steps it happened on
    for step in steps:
        action = step["action"]
        if action.startswith("tried to "):  # how agent.py writes a failed action: 'tried to type but it failed: ...'
            cause = "agent"
        # startswith: a slow page adds the wait to the outcome. Typing is left out, as it seldom changes what is clickable.
        elif not step["outcome"].startswith(NO_CHANGE) or action.startswith("typed"):
            continue
        elif action.startswith(("clicked", "pressed")):  # a control or search that does nothing, or the wrong place
            cause = "unclear"
        else:  # scrolling at the end of the page, or going back from the first one
            cause = "agent"
        problems.setdefault((cause, action), []).append(step["step"])

    found = []
    for (cause, action), numbers in problems.items():
        where = f"step{'s' if len(numbers) > 1 else ''} {', '.join(map(str, numbers))}: {action}"
        found.append(problem(cause, "An action failed" if action.startswith("tried to ") else "An action changed nothing", where))
    return found


def measured_problems(report: dict) -> list[dict]:
    """What was measured that a person like this would run into: slow pages, no dark mode for someone
    who uses it, and movement for someone who asked for less. Waits depend on the persona's simulated
    computer and connection, so the evidence says which they were."""
    problems = []
    persona, measured = report["persona"], report["measured"]
    waits = [(f"the first page ({report['url']})", measured["first_load_seconds"])]
    waits += [(f"step {step['step']}: {step['action']}", step["wait_seconds"]) for step in report["steps"]]
    slow = [(where, seconds) for where, seconds in waits if seconds > SLOW_SECONDS]
    if slow:
        where, seconds = max(slow, key=lambda wait: wait[1])
        device = f", on a {persona['device']} computer with {persona['connection']} internet" if persona else ""
        loads = f"{len(slow)} page load{'s' if len(slow) > 1 else ''}"
        problems.append(problem("site", f"{loads} took over {SLOW_SECONDS:g} s{device}",
                                f"slowest: {where}, {seconds} s"))

    look = measured["first_look"]
    if persona and look:
        if persona["theme"] == "dark" and not look["follows_dark_mode"]:
            problems.append(problem("site", "No dark mode, though this persona's computer asks for one",
                                    f"the page stayed {look['looks']}, brightness {look['brightness']}"))
        if persona["motion"] == "minimal" and look["respects_reduced_motion"] is False:
            problems.append(problem("site", "Keeps its animations although this persona's computer asks for less motion",
                                    f"{look['animations']} animations running, {look['looping']} of them forever"))
    return problems


def find_problems(report: dict) -> list[dict]:
    """Every problem the run found, the site's first, then the unclear ones, then the agent's mistakes."""
    found = claim_problems(report["claims"] or []) + step_problems(report["steps"]) + measured_problems(report)
    return sorted(found, key=lambda p: CAUSE_ORDER[p["cause"]])  # sorted() keeps the order within a cause


def print_problems(problems: list[dict]) -> None:
    """Show the problems on the console."""
    print("\nProblems:" if problems else "\nProblems: none found.")
    for p in problems:
        print(f"  [{p['cause']}] {p['problem']} ({p['evidence']})")
