// Runs before the page is drawn. It sets the chosen theme and, once the forecasts in this
// page are out of date, asks for the newest ones and holds the old numbers back until they come.
try {
  const root = document.documentElement, { theme, symbol } = JSON.parse(localStorage.getItem("trades-ui-v3")) || {};
  if (theme) root.dataset.theme = theme;
  if (Date.now() > __STALE__) {
    root.classList.add("wait");
    window.newest = fetch(`live/start.json?s=${encodeURIComponent(symbol || "SPY")}`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  }
} catch { /* a private window: main.js asks instead */ }
