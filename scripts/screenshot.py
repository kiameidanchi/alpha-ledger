"""Screenshot the dashboard in light and dark mode for the README.

    uv run python scripts/screenshot.py

Serves ./site on a local port, opens it in headless Chromium (Playwright),
waits for the charts, and writes results/figures/dashboard-{light,dark}.png.
"""

from __future__ import annotations

import functools
import http.server
import os
import socketserver
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def serve(directory: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    handler.log_message = lambda *a, **k: None
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]


def main() -> int:
    from playwright.sync_api import sync_playwright

    out = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    httpd, port = serve(ROOT / "site")
    errors: list[str] = []
    try:
        with sync_playwright() as p:
            exe = os.environ.get("CHROME_PATH")
            browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
            for scheme in ("light", "dark"):
                ctx = browser.new_context(
                    viewport={"width": 1280, "height": 900},
                    device_scale_factor=2,
                    color_scheme=scheme,
                )
                page = ctx.new_page()
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle")
                page.wait_for_function("document.querySelectorAll('canvas').length >= 3")
                page.wait_for_timeout(800)
                page.screenshot(
                    path=str(out / f"dashboard-{scheme}.png"),
                    clip={"x": 0, "y": 0, "width": 1280, "height": 900},
                )
                ctx.close()
            browser.close()
    finally:
        httpd.shutdown()
    if errors:
        print("page errors:", *errors, sep="\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
