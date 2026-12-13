"""Step 3.1: the persona's device. How fast their computer and internet are, simulated in the browser.
(How long pages then take is measured by settle() in actions.py.)

Chrome can slow a page down on purpose, as its DevTools do: run the page's scripts several times
slower (an older or cheaper computer) and hold back its downloads (a slow connection). Playwright
reaches these settings through a CDP session, a direct line to the Chrome DevTools Protocol.
"""

from playwright.async_api import Page

# How many times slower than this laptop the persona's computer runs the page's scripts.
CPU_SLOWDOWN = {"fast": 1, "average": 2, "slow": 4}

# Internet speed: extra delay on every request (ms), and download/upload speed in megabits per second.
# "fast" leaves this machine's own connection as it is; "slow" matches Lighthouse's slow-4G test.
CONNECTIONS = {
    "fast": None,
    "average": {"latency_ms": 40, "down_mbps": 10, "up_mbps": 5},
    "slow": {"latency_ms": 150, "down_mbps": 1.6, "up_mbps": 0.75},
}


async def simulate_device(page: Page, device: str, connection: str) -> None:
    """Make `page` run at the speed of the persona's computer and internet, for the rest of the run."""
    cdp = await page.context.new_cdp_session(page)
    await cdp.send("Emulation.setCPUThrottlingRate", {"rate": CPU_SLOWDOWN[device]})
    network = CONNECTIONS[connection]
    if network:
        await cdp.send("Network.enable")
        await cdp.send("Network.emulateNetworkConditions", {
            "offline": False,
            "latency": network["latency_ms"],
            "downloadThroughput": network["down_mbps"] * 125_000,  # CDP wants bytes per second
            "uploadThroughput": network["up_mbps"] * 125_000,
        })
