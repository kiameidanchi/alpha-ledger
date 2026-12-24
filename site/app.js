/* alpha-ledger dashboard. Static: reads the JSON files the daily job writes. */
(() => {
  "use strict";

  const TICKERS = ["SPY", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "JPM", "V",
    "UNH", "XOM", "JNJ", "PG", "MA", "HD", "COST", "AVGO", "LLY", "NFLX"];
  const NICE = {
    always_up: "Always up", coin_flip: "Coin flip", hist_up_rate: "Historical up-rate", momentum: "Momentum",
    logistic_l2: "Logistic (L2)", lgbm_direction: "LightGBM", ensemble: "Ensemble",
    yesterday_vol: "Yesterday's vol", ewma_vol: "EWMA", garch11: "GARCH(1,1)", gjr_garch: "GJR-GARCH",
    egarch: "EGARCH", har_rv: "HAR-RV", ridge_logvar: "Ridge", lgbm_logvar: "LightGBM",
    lstm: "LSTM", tcn: "TCN", transformer: "Transformer",
  };
  const TASK = { direction: "Direction", relative: "Beats SPY", var1: "Volatility, 1 day", var5: "Volatility, 5 days" };
  const isProb = (t) => t === "direction" || t === "relative";
  const state = { ticker: "SPY", period: "backtest", pf: "backtest", charts: {}, cache: {} };

  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const pct = (x, d = 1) => (x == null || !isFinite(x) ? "n/a" : `${(100 * x).toFixed(d)}%`);
  const num = (x, d = 3) => (x == null || !isFinite(x) ? "n/a" : Number(x).toFixed(d));
  const nice = (m) => NICE[m] || m;
  const plural = (n) => `${n} day${n === 1 ? "" : "s"}`;
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  async function getJSON(path) {
    if (path in state.cache) return state.cache[path];
    let data = null;
    try {
      const r = await fetch(path, { cache: "no-cache" });
      if (r.ok) data = await r.json();
    } catch (_) { /* missing file: show an empty state */ }
    state.cache[path] = data;
    return data;
  }

  function chartDefaults() {
    Chart.defaults.font.family = css("--sans");
    Chart.defaults.font.size = 12;
    Chart.defaults.color = css("--muted");
    Chart.defaults.borderColor = css("--rule");
    Chart.defaults.animation = false;
    Chart.defaults.maintainAspectRatio = false;
    Chart.defaults.plugins.legend.labels.boxWidth = 12;
  }

  function draw(id, config) {
    if (state.charts[id]) state.charts[id].destroy();
    state.charts[id] = new Chart($(id), config);
  }

  /* ---------------------------------------------------------------- headline */
  function renderHeadline(bt, board, versions) {
    const cards = [];
    const dir = bt?.tasks?.direction || [];
    const v1 = bt?.tasks?.var1 || [];
    const ref = dir.find((r) => r.model === dir[0]?.reference);
    const bestML = dir.filter((r) => r.family !== "baseline").sort((a, b) => a.logloss - b.logloss)[0];
    if (bestML && ref) {
      const edge = bestML.accuracy - ref.accuracy;
      cards.push(card(edge > 0.005 ? "flat" : "", "direction, backtest",
        pct(bestML.accuracy), `${nice(bestML.model)} vs ${pct(ref.accuracy)} for ${nice(ref.model).toLowerCase()}. DM p = ${num(bestML.dm_p, 2)}.`));
    }
    const garch = v1.find((r) => r.model === "garch11");
    const bestVol = v1.filter((r) => r.model !== "garch11").sort((a, b) => a.qlike - b.qlike)[0];
    if (bestVol && garch) {
      const gain = 1 - bestVol.qlike / garch.qlike;
      cards.push(card(gain > 0 ? "good" : "flat", "volatility, backtest",
        `${pct(gain, 0)} lower error`, `${nice(bestVol.model)} vs GARCH(1,1), QLIKE ${num(bestVol.qlike)} vs ${num(garch.qlike)}.`));
    }
    const pf = state.cache["data/backtest/portfolio.json"];
    if (pf?.stats) {
      cards.push(card("", "simulated portfolio, backtest",
        `Sharpe ${num(pf.stats.sharpe, 2)}`, `SPY ${num(pf.spy_stats.sharpe, 2)}. Max drawdown ${pct(pf.stats.max_drawdown, 0)} vs ${pct(pf.spy_stats.max_drawdown, 0)}.`));
    }
    const days = board?.rows?.length ? Math.max(...board.rows.map((r) => r.days || 0)) : 0;
    cards.push(card("", "live record", plural(days), days ? `Scored since ${board.rows[0].since}.` : "The live record starts with the first session after launch."));
    $("headline-cards").innerHTML = cards.join("");
    $("stamp-asof").textContent = board?.as_of || "not started";
    $("stamp-days").textContent = String(days);
    $("stamp-models").textContent = String((versions?.models || []).filter((m) => m.status === "live").length);
  }

  function card(cls, k, v, s) {
    return `<div class="card ${cls}"><p class="k">${esc(k)}</p><p class="v">${esc(v)}</p><p class="s">${esc(s)}</p></div>`;
  }

  /* ---------------------------------------------------------------- explorer */
  function renderChips() {
    $("ticker-chips").innerHTML = TICKERS.map((t) =>
      `<button type="button" data-ticker="${t}" aria-pressed="${t === state.ticker}">${t}</button>`).join("");
    $("ticker-chips").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-ticker]");
      if (!b) return;
      state.ticker = b.dataset.ticker;
      for (const x of $("ticker-chips").querySelectorAll("button")) x.setAttribute("aria-pressed", String(x === b));
      renderStock();
    });
    document.querySelectorAll("[data-period]").forEach((b) => b.addEventListener("click", () => {
      state.period = b.dataset.period;
      document.querySelectorAll("[data-period]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      renderStock();
    }));
  }

  async function renderStock() {
    const d = state.period === "live" && !state.hasLive ? null : await getJSON(`data/${state.period}/stocks/${state.ticker}.json`);
    const note = $("explore-note");
    if (!d || !d.dates?.length) {
      note.textContent = state.period === "live"
        ? "No live predictions for this stock yet. The first appear after the first session following launch."
        : "No backtest history found. Run the backtest to create it.";
      draw("chart-dir", { type: "line", data: { labels: [], datasets: [] } });
      draw("chart-vol", { type: "line", data: { labels: [], datasets: [] } });
      $("dir-summary").textContent = ""; $("vol-summary").textContent = "";
      return;
    }
    note.textContent = state.period === "live"
      ? "Live predictions, each committed before the session it predicts."
      : "Out-of-sample predictions from the walk-forward backtest: every point was predicted by a model trained only on earlier data.";
    const up = css("--up"), down = css("--down"), accent = css("--accent"), muted = css("--muted");
    const scored = d.actual_up.map((a, i) => (a == null || d.p_up[i] == null ? null : ((d.p_up[i] > 0.5) === (a === 1) ? 1 : 0))).filter((x) => x != null);
    const acc = scored.length ? scored.reduce((s, x) => s + x, 0) / scored.length : null;
    const upRate = d.actual_up.filter((a) => a != null);
    $("dir-summary").textContent = acc == null ? "" : `hit rate ${pct(acc)} over ${plural(scored.length)} (up days ${pct(upRate.reduce((s, x) => s + x, 0) / upRate.length)})`;
    draw("chart-dir", {
      type: "line",
      data: {
        labels: d.dates,
        datasets: [
          { label: "P(up), predicted", data: d.p_up, borderColor: accent, borderWidth: 1.4, pointRadius: 0, tension: 0 },
          { label: "Up day", type: "scatter", data: d.actual_up.map((a, i) => (a === 1 ? { x: d.dates[i], y: 0.6 } : null)).filter(Boolean), backgroundColor: up, pointRadius: 1.8 },
          { label: "Down day", type: "scatter", data: d.actual_up.map((a, i) => (a === 0 ? { x: d.dates[i], y: 0.4 } : null)).filter(Boolean), backgroundColor: down, pointRadius: 1.8 },
        ],
      },
      options: {
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { type: "category", ticks: { maxTicksLimit: 6, maxRotation: 0 } },
          y: { min: 0.35, max: 0.65, ticks: { callback: (v) => `${Math.round(v * 100)}%` } },
        },
        plugins: { tooltip: { filter: (item) => item.datasetIndex === 0 } },
      },
    });
    const ann = (v) => (v == null ? null : v * Math.sqrt(252));
    const real = d.actual_vol.map(ann);
    const roll = real.map((_, i) => {
      const w = real.slice(Math.max(0, i - 20), i + 1).filter((x) => x != null);
      return w.length >= 5 ? Math.sqrt(w.reduce((s, x) => s + x * x, 0) / w.length) : null;
    });
    const pred = d.pred_vol.map(ann);
    const pairs = pred.map((p, i) => (p != null && real[i] != null ? Math.abs(p - real[i]) : null)).filter((x) => x != null);
    $("vol-summary").textContent = pairs.length ? `mean abs error ${pct(pairs.reduce((s, x) => s + x, 0) / pairs.length)} (annualised)` : "";
    draw("chart-vol", {
      type: "line",
      data: {
        labels: d.dates,
        datasets: [
          { label: "Predicted", data: pred, borderColor: accent, borderWidth: 1.5, pointRadius: 0 },
          { label: "Realised, 21-day", data: roll, borderColor: css("--ink"), borderWidth: 1.2, pointRadius: 0, borderDash: [4, 3] },
          { label: "Realised, daily", type: "scatter", data: real.map((y, i) => (y == null ? null : { x: d.dates[i], y })).filter(Boolean), backgroundColor: muted + "55", pointRadius: 1.2 },
        ],
      },
      options: {
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { type: "category", ticks: { maxTicksLimit: 6, maxRotation: 0 } },
          y: { beginAtZero: true, ticks: { callback: (v) => `${Math.round(v * 100)}%` } },
        },
      },
    });
  }

  /* ---------------------------------------------------------------- scoreboard */
  function renderBoard(board, versions) {
    const live = (versions?.models || []).filter((m) => m.status === "live");
    const rows = board?.rows || [];
    const head = `<thead><tr><th>Task</th><th>Model</th><th>Live since</th><th class="num">Days</th><th class="num">Live</th><th class="num">Baseline, same days</th><th class="num">Backtest</th></tr></thead>`;
    if (!live.length) { $("board").innerHTML = head + `<tbody><tr><td colspan="7">No models registered yet.</td></tr></tbody>`; return; }
    const body = live.map((m) => {
      const r = rows.find((x) => x.task === m.task && x.model === m.model && String(x.version) === String(m.version));
      const dir = isProb(m.task);
      const liveV = r ? (dir ? pct(r.accuracy) : num(r.loss)) : "pending";
      const refV = r ? (dir ? pct(r.ref_accuracy) : num(r.ref_loss)) : "pending";
      let cls = "";
      if (r) cls = dir ? (r.accuracy > r.ref_accuracy ? "better" : "worse") : (r.loss < r.ref_loss ? "better" : "worse");
      const bt = dir ? pct(m.backtest?.accuracy) : num(m.backtest?.qlike);
      return `<tr><td>${esc(TASK[m.task])}</td><td>${esc(nice(m.model))} <span class="mono">v${esc(m.version)}</span></td><td class="mono">${esc(r?.since || m.since)}</td><td class="num">${r?.days || 0}</td><td class="num ${cls}">${liveV}</td><td class="num">${refV}</td><td class="num">${bt}</td></tr>`;
    }).join("");
    $("board").innerHTML = head + `<tbody>${body}</tbody>`;
  }

  /* ---------------------------------------------------------------- portfolio */
  async function renderPortfolio() {
    const d = state.pf === "live" && !state.hasLive ? null : await getJSON(`data/${state.pf}/portfolio.json`);
    if (!d || !d.dates?.length) {
      draw("chart-pf", { type: "line", data: { labels: [], datasets: [] } });
      $("pf-stats").innerHTML = `<tbody><tr><td>${state.pf === "live" ? "The live portfolio starts trading after the first live session." : "No backtest portfolio found."}</td></tr></tbody>`;
      return;
    }
    draw("chart-pf", {
      type: "line",
      data: {
        labels: d.dates,
        datasets: [
          { label: "Simulated portfolio", data: d.equity, borderColor: css("--accent"), borderWidth: 1.6, pointRadius: 0 },
          { label: "Buy and hold SPY", data: d.spy, borderColor: css("--muted"), borderWidth: 1.2, pointRadius: 0, borderDash: [5, 3] },
        ],
      },
      options: {
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { type: "category", ticks: { maxTicksLimit: 7, maxRotation: 0 } },
          y: { ticks: { callback: (v) => `$${Number(v).toLocaleString()}` } },
        },
      },
    });
    const s = d.stats, b = d.spy_stats;
    const row = (k, a, c, f) => `<tr><td>${k}</td><td class="num">${f(a)}</td><td class="num">${f(c)}</td></tr>`;
    $("pf-stats").innerHTML = `<thead><tr><th></th><th class="num">Portfolio</th><th class="num">SPY</th></tr></thead><tbody>${
      row("Total return", s.total_return, b.total_return, pct) +
      row("Annual return", s.cagr, b.cagr, pct) +
      row("Volatility", s.ann_vol, b.ann_vol, pct) +
      row("Sharpe", s.sharpe, b.sharpe, (x) => num(x, 2)) +
      row("Sortino", s.sortino, b.sortino, (x) => num(x, 2)) +
      row("Max drawdown", s.max_drawdown, b.max_drawdown, (x) => pct(x, 1)) +
      `<tr><td>Turnover, per year</td><td class="num">${num(s.turnover_annual, 1)}x</td><td class="num">0x</td></tr>`
    }</tbody>`;
  }

  function wirePortfolio() {
    document.querySelectorAll("[data-pf]").forEach((b) => b.addEventListener("click", () => {
      state.pf = b.dataset.pf;
      document.querySelectorAll("[data-pf]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      renderPortfolio();
    }));
  }

  /* ---------------------------------------------------------------- versions */
  function renderVersions(versions) {
    const ms = versions?.models || [];
    const head = `<thead><tr><th>Status</th><th>Task</th><th>Model</th><th>Since</th><th class="num">Backtest score</th><th class="num">vs reference</th><th class="num">DM p</th></tr></thead>`;
    const body = ms.map((m) => {
      const dir = isProb(m.task);
      const st = m.family === "baseline" ? "base" : m.status;
      const label = st === "base" ? "baseline" : st;
      const score = dir ? pct(m.backtest?.accuracy) : `QLIKE ${num(m.backtest?.qlike)}`;
      const ratio = dir ? m.backtest?.logloss_ratio : m.backtest?.qlike_ratio;
      return `<tr><td><span class="tag ${st}">${label}</span></td><td>${esc(TASK[m.task])}</td><td>${esc(nice(m.model))} <span class="mono">v${esc(m.version)}</span></td><td class="mono">${esc(m.since)}</td><td class="num">${score}</td><td class="num">${num(ratio, 4)}</td><td class="num">${num(m.backtest?.dm_p, 3)}</td></tr>`;
    }).join("");
    $("versions").innerHTML = head + `<tbody>${body || '<tr><td colspan="7">No models registered yet.</td></tr>'}</tbody>`;
  }

  async function main() {
    chartDefaults();
    const [bt, board, versions] = await Promise.all([
      getJSON("data/backtest/summary.json"), getJSON("data/live/scoreboard.json"), getJSON("data/versions.json"),
      getJSON("data/backtest/portfolio.json"),
    ]);
    state.hasLive = Boolean(board && board.as_of && board.as_of !== "not started");
    renderHeadline(bt, board, versions);
    renderChips();
    wirePortfolio();
    renderBoard(board, versions);
    renderVersions(versions);
    await Promise.all([renderStock(), renderPortfolio()]);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => location.reload());
  }

  document.addEventListener("DOMContentLoaded", main);
})();
