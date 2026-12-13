"""Step 2.4: a fixed test set. Run each task a few times and report how often the agent succeeds.

Run it:  python evaluate.py        (3 runs per task)
         python evaluate.py 5      (5 runs per task)

It tests whichever model MODEL_NAME (and MODEL_BASE_URL, MODEL_API_KEY) points at, so to compare
two models, run it once for each and compare the tables.
"""

import asyncio
import sys
import time
from statistics import mean

from agent import run_agent
from model import LLM, MODEL_NAME

# Each task: where to start, the goal, and a piece of the final address that proves it was reached.
TASKS = [
    {"name": "react.dev: useState docs", "url": "https://react.dev",
     "goal": "Find the documentation page for the useState hook", "expect": "/reference/react/useState"},
    {"name": "Wikipedia: Alan Turing", "url": "https://en.wikipedia.org",
     "goal": "Find the Wikipedia article about Alan Turing", "expect": "/wiki/Alan_Turing"},
    {"name": "Bookshop: Himalayas book", "url": "https://books.toscrape.com",
     "goal": "Open the page of the book \"It's Only the Himalayas\"", "expect": "its-only-the-himalayas"},
    {"name": "Python docs: json module", "url": "https://docs.python.org/3/",
     "goal": "Find the documentation for the json module", "expect": "/library/json.html"},
]


async def run_once(task: dict) -> dict:
    """Run one task once. Success means the model said done while on the expected page."""
    start = time.perf_counter()
    try:
        result = await run_agent(task["url"], task["goal"])
    except Exception as error:  # a crash counts as a failed run, and the test set carries on
        print(f"Run crashed: {error!r}")
        return {"success": False, "status": "crashed", "steps": 0, "seconds": time.perf_counter() - start}
    return {
        "success": result.status == "done" and task["expect"] in result.url,
        "status": result.status,
        "steps": result.steps,
        "seconds": time.perf_counter() - start,
    }


async def evaluate(runs: int) -> None:
    """Run every task `runs` times, then print a table: success rate, and steps and time when it worked."""
    print(f"Loading {MODEL_NAME}...")
    await LLM.ainvoke("Say OK")  # load the model first, so loading time is not counted in the first run

    rows = []
    total_wins = 0
    for task in TASKS:
        results = []
        for n in range(1, runs + 1):
            print(f"\n===== {task['name']}, run {n} of {runs} =====")
            r = await run_once(task)
            print(f"===== {'SUCCESS' if r['success'] else 'FAIL'}: {r['status']}, "
                  f"{r['steps']} steps, {r['seconds']:.0f}s")
            results.append(r)
        wins = [r for r in results if r["success"]]
        total_wins += len(wins)
        steps = f"{mean(r['steps'] for r in wins):.1f}" if wins else "-"
        seconds = f"{mean(r['seconds'] for r in wins):.0f}s" if wins else "-"
        endings = ", ".join(sorted(r["status"] for r in results))
        rows.append((task["name"], f"{len(wins)}/{runs}", steps, seconds, endings))

    print(f"\nModel: {MODEL_NAME}, {runs} runs per task")
    print(f"{'Task':28} {'Success':>8} {'Steps':>6} {'Time':>6}   How the runs ended")
    for name, success, steps, seconds, endings in rows:
        print(f"{name:28} {success:>8} {steps:>6} {seconds:>6}   {endings}")
    print(f"{'Overall':28} {f'{total_wins}/{runs * len(TASKS)}':>8}")
    print("(Steps and Time are averages over the successful runs.)")


if __name__ == "__main__":
    asyncio.run(evaluate(int(sys.argv[1]) if len(sys.argv) > 1 else 3))
