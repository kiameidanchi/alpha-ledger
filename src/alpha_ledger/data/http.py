"""Small HTTP helper with retries and a polite user agent."""

from __future__ import annotations

import time

import requests

USER_AGENT = "alpha-ledger research bot (+https://github.com/kiameidanchi/alpha-ledger)"


def get_text(url: str, timeout: float = 30, retries: int = 3, params: dict | None = None) -> str:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(
                url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT}
            )
            r.raise_for_status()
            return r.text
        except requests.RequestException as e:  # network errors are retried
            last = e
            time.sleep(5 * 2**attempt)
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last}")
