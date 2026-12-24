"""Take the README's picture of kiameidanchi.com/trades, in light and in dark.

    cd trades && npm ci && npm run build && cd ..
    uv run python scripts/screenshot.py

Run it by hand when the page's design changes. It serves build/trades-site on a
local port, opens it in headless Chromium (Playwright), waits for the chart, and
writes results/figures/trades-{light,dark}.png.
"""

from __future__ import annotations

import functools
import http.server
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "build" / "trades-site"
SIZE = {"width": 1280, "height": 800}


def main() -> int:
    from PIL import Image
    from playwright.sync_api import sync_playwright

    if not (SITE / "trades" / "index.html").exists():
        print("Build the page first: cd trades && npm ci && npm run build")
        return 1
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SITE))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME_PATH"))
        for scheme in ("light", "dark"):
            page = browser.new_page(viewport=SIZE, device_scale_factor=2, color_scheme=scheme)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{server.server_port}/trades/")
            page.wait_for_selector("#chart canvas")
            page.wait_for_timeout(1000)
            file = ROOT / "results" / "figures" / f"trades-{scheme}.png"
            page.screenshot(path=file)
            page.close()
            # 256 colours are plenty for a chart and make the file less than half as big.
            Image.open(file).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(file)
        browser.close()
    server.shutdown()
    if errors:
        print("page errors:", *errors, sep="\n")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
