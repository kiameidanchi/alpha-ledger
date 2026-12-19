/* kiameidanchi.com/trades: market candles and alpha-ledger ghost candles. */
(() => {
  "use strict";
  const LC = () => window.LightweightCharts;
  const $ = (id) => document.getElementById(id);
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const fmt = (x, d = 2) => (x == null || !isFinite(x) ? "–" : Number(x).toFixed(d));
  const pct = (x, d = 2) => (x == null || !isFinite(x) ? "–" : `${x >= 0 ? "+" : ""}${(100 * x).toFixed(d)}%`);
  const DAY = 86400;

  const saved = (() => { try { return JSON.parse(localStorage.getItem("trades-ui") || "{}"); } catch (_) { return {}; } })();
  const state = {
    symbol: saved.symbol || "SPY", tf: saved.tf || "D", view: saved.view || "market",
    range: saved.range || "6M", theme: saved.theme || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark"),
    data: {}, index: null, chart: null, series: {},
  };
  const persist = () => { try { localStorage.setItem("trades-ui", JSON.stringify({ symbol: state.symbol, tf: state.tf, view: state.view, range: state.range, theme: state.theme })); } catch (_) { /* private mode */ } };

  async function getJSON(path) {
    const r = await fetch(path, { cache: "no-cache" });
    if (!r.ok) throw new Error(`${path}: ${r.status}`);
    return r.json();
  }

  async function load(sym) {
    if (!state.data[sym]) state.data[sym] = await getJSON(`data/${encodeURIComponent(sym)}.json`);
    return state.data[sym];
  }

  /* ------------------------------------------------------------ bars */
  function dailyBars(d) {
    const c = d.candles;
    return c.t.map((t, i) => ({ time: t, open: c.o[i], high: c.h[i], low: c.l[i], close: c.c[i], volume: c.v[i] }));
  }

  function aggregate(bars, tf) {
    if (tf === "D") return bars;
    const key = (t) => {
      const dt = new Date(t * 1000);
      if (tf === "M") return Date.UTC(dt.getUTCFullYear(), dt.getUTCMonth(), 1) / 1000;
      const dow = (dt.getUTCDay() + 6) % 7; // Monday = 0
      return t - dow * DAY;
    };
    const out = [];
    let cur = null;
    for (const b of bars) {
      const k = key(b.time);
      if (!cur || cur.time !== k) {
        cur = { time: k, open: b.open, high: b.high, low: b.low, close: b.close, volume: b.volume };
        out.push(cur);
      } else {
        cur.high = Math.max(cur.high, b.high); cur.low = Math.min(cur.low, b.low);
        cur.close = b.close; cur.volume += b.volume;
      }
    }
    return out;
  }

  function ghostBars(d) {
    const g = d.ghost;
    const bars = g.t.map((t, i) => ({ time: t, open: g.o[i], high: g.h[i], low: g.l[i], close: g.c[i], p: g.p[i], src: g.src[i], hit: g.hit[i] }));
    if (d.next) bars.push({ time: d.next.t, open: d.next.o, high: d.next.h, low: d.next.l, close: d.next.c, p: d.next.p, src: d.next.source === "live" ? "L" : "B", hit: null, next: true });
    return bars;
  }

  /* ------------------------------------------------------------ chart */
  function chartOptions() {
    return {
      autoSize: true,
      layout: {
        background: { type: "solid", color: css("--bg") }, textColor: css("--muted"),
        fontFamily: css("--font"), fontSize: 12, attributionLogo: true,
        panes: { separatorColor: css("--line"), enableResize: false },
      },
      grid: { vertLines: { color: css("--line") + "80" }, horzLines: { color: css("--line") + "80" } },
      crosshair: { mode: LC().CrosshairMode.Normal },
      rightPriceScale: { borderColor: css("--line") },
      timeScale: { borderColor: css("--line"), rightOffset: 6, minBarSpacing: 0.5 },
      handleScroll: { vertTouchDrag: false },
    };
  }

  function buildChart() {
    if (state.chart) state.chart.remove();
    state.series = {};
    const chart = LC().createChart($("chart"), chartOptions());
    state.chart = chart;
    chart.subscribeCrosshairMove(updateLegend);
    return chart;
  }

  function seriesColors(faint) {
    const a = faint ? "59" : "";
    return {
      upColor: css("--up") + a, downColor: css("--down") + a, borderVisible: false,
      wickUpColor: css("--up") + a, wickDownColor: css("--down") + a,
    };
  }

  async function render(keepRange = false) {
    const d = await load(state.symbol);
    const chart = state.chart || buildChart();
    const prevRange = keepRange ? chart.timeScale().getVisibleRange() : null;
    for (const s of Object.values(state.series)) chart.removeSeries(s);
    state.series = {};
    const predict = state.view === "predict" && state.tf === "D";
    $("tf-note").hidden = !(state.view === "predict" && state.tf !== "D");

    const bars = aggregate(dailyBars(d), state.tf);
    state.bars = bars;
    const price = chart.addSeries(LC().CandlestickSeries, { ...seriesColors(predict), priceLineVisible: !predict, lastValueVisible: true });
    price.setData(bars.map(({ volume, ...b }) => b));
    state.series.price = price;

    const vol = chart.addSeries(LC().HistogramSeries, { priceFormat: { type: "volume" }, priceScaleId: "", lastValueVisible: false, priceLineVisible: false });
    vol.priceScale().applyOptions({ scaleMargins: { top: predict ? 0.88 : 0.8, bottom: 0 } });
    vol.setData(bars.map((b) => ({ time: b.time, value: b.volume, color: (b.close >= b.open ? css("--up") : css("--down")) + (predict ? "26" : "55") })));
    state.series.vol = vol;

    state.ghostMap = new Map();
    if (predict) {
      const gb = ghostBars(d);
      const gu = css("--ghost-up"), gd = css("--ghost-down");
      const ghost = chart.addSeries(LC().CandlestickSeries, {
        upColor: "rgba(0,0,0,0)", downColor: "rgba(0,0,0,0)", borderVisible: true,
        borderUpColor: gu, borderDownColor: gd, wickUpColor: gu, wickDownColor: gd,
        priceLineVisible: false, lastValueVisible: false,
      });
      ghost.setData(gb.map((b) => {
        const up = b.p >= 0.5;
        const item = { time: b.time, open: b.open, high: b.high, low: b.low, close: b.close };
        if (b.next) Object.assign(item, { color: (up ? gu : gd) + "40" });
        return item;
      }));
      for (const b of gb) state.ghostMap.set(b.time, b);
      state.series.ghost = ghost;
      if (d.next) {
        LC().createSeriesMarkers(ghost, [{ time: d.next.t, position: d.next.p >= 0.5 ? "aboveBar" : "belowBar", color: d.next.p >= 0.5 ? gu : gd, shape: d.next.p >= 0.5 ? "arrowUp" : "arrowDown", text: `Next ${(100 * d.next.p).toFixed(0)}%` }]);
      }
      const conf = chart.addSeries(LC().HistogramSeries, { priceLineVisible: false, lastValueVisible: false, base: 0, priceFormat: { type: "custom", minMove: 0.1, formatter: (v) => `${v.toFixed(1)}%` } }, 1);
      conf.setData(gb.filter((b) => !b.next).map((b) => ({ time: b.time, value: 100 * (b.p - 0.5), color: b.hit ? css("--up") : css("--down") })));
      state.series.conf = conf;
      const panes = chart.panes();
      if (panes[1]) panes[1].setHeight(90);
    }

    if (prevRange) chart.timeScale().setVisibleRange(prevRange);
    else applyRange();
    updateLegend({});
    renderNext(d);
    $("symbol-name").textContent = state.symbol;
    document.querySelectorAll("#watchlist button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.sym === state.symbol)));
  }

  function applyRange() {
    const bars = state.bars;
    if (!bars || !bars.length) return;
    const last = bars[bars.length - 1].time;
    let ghostEnd = last;
    const d = state.data[state.symbol];
    if (state.view === "predict" && state.tf === "D" && d.next) ghostEnd = Math.max(last, d.next.t);
    const back = { "1M": 31, "3M": 92, "6M": 183, "1Y": 366, "5Y": 1827 }[state.range];
    let from = bars[0].time;
    if (back) from = last - back * DAY;
    if (state.range === "YTD") from = Date.UTC(new Date(last * 1000).getUTCFullYear(), 0, 1) / 1000;
    // Logical indices instead of times, so there is room on the right for the
    // newest bar's label, the way charting sites leave a gap after the last bar.
    let fromIdx = bars.findIndex((b) => b.time >= from);
    if (fromIdx < 0) fromIdx = 0;
    const extra = ghostEnd > last ? 1 : 0;
    state.chart.timeScale().setVisibleLogicalRange({ from: fromIdx, to: bars.length - 1 + extra + 3 });
  }

  /* ------------------------------------------------------------ legend */
  function updateLegend(param) {
    const bars = state.bars || [];
    let bar = param && param.time ? state.series.price && param.seriesData.get(state.series.price) : null;
    let t = param && param.time;
    if (!bar && bars.length) { bar = bars[bars.length - 1]; t = bar.time; }
    const idx = bars.findIndex((b) => b.time === t);
    const prev = idx > 0 ? bars[idx - 1] : null;
    const chg = bar && prev ? bar.close / prev.close - 1 : null;
    const cls = chg == null ? "" : chg >= 0 ? "up" : "down";
    const tfLabel = { D: "1D", W: "1W", M: "1M" }[state.tf];
    let html = "";
    if (bar) {
      html += `<div><span class="sym">${state.symbol}</span><span class="k">${tfLabel}</span>` +
        `<span class="k">O</span> <span class="${cls}">${fmt(bar.open)}</span>` +
        `<span class="k">H</span> <span class="${cls}">${fmt(bar.high)}</span>` +
        `<span class="k">L</span> <span class="${cls}">${fmt(bar.low)}</span>` +
        `<span class="k">C</span> <span class="${cls}">${fmt(bar.close)}</span>` +
        ` <span class="${cls}">${pct(chg)}</span></div>`;
    }
    const g = state.ghostMap && state.ghostMap.get(t);
    if (g) {
      const up = g.p >= 0.5;
      const range = (g.high / g.open - 1);
      const outcome = g.next ? "next session" : g.hit ? "right call" : "wrong call";
      html += `<div class="row2"><span class="${up ? "g-up" : "g-down"}">Ghost ${up ? "▲" : "▼"} P(up) ${(100 * g.p).toFixed(1)}%</span>` +
        `<span class="k">range ±${(100 * range).toFixed(2)}%</span><span class="k">${g.src === "L" ? "live" : "backtest"} · ${outcome}</span></div>`;
    }
    $("legend").innerHTML = html;
  }

  /* ------------------------------------------------------------ side panel */
  function renderNext(d) {
    const n = d.next;
    const el = $("next-card");
    if (!n) {
      el.innerHTML = `<h3>Next session</h3><p>No prediction published for the next session yet.</p>`;
      return;
    }
    const up = n.p >= 0.5;
    const w = Math.min(50, Math.abs(n.p - 0.5) * 100 * 5);
    const color = up ? css("--ghost-up") : css("--ghost-down");
    const dateStr = new Date(n.t * 1000).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short", timeZone: "UTC" });
    el.innerHTML = `<h3>${state.symbol} · next session, ${dateStr}</h3>` +
      `<div class="big ${up ? "g-up" : "g-down"}">${up ? "▲" : "▼"} ${(100 * n.p).toFixed(1)}% up</div>` +
      `<div class="meter" aria-hidden="true"><i style="background:${color};${up ? `left:50%;width:${w}%` : `left:${50 - w}%;width:${w}%`}"></i><b></b></div>` +
      `<p>Expected range ±${(100 * n.sigma).toFixed(2)}% · made after the close of ${n.as_of}${n.source === "live" ? ", published before the open" : ""}</p>`;
  }

  function renderWatchlist() {
    const rows = state.index.tickers.map((r) => {
      const n = r.next;
      const call = n ? `<span class="${n.p >= 0.5 ? "g-up" : "g-down"}">${n.p >= 0.5 ? "▲" : "▼"}${(100 * n.p).toFixed(0)}%</span>` : "<span>–</span>";
      return `<li><button type="button" role="option" data-sym="${r.ticker}" aria-selected="${r.ticker === state.symbol}">` +
        `<span class="sym">${r.ticker}</span><span>${fmt(r.last)}</span><span class="${r.chg >= 0 ? "up" : "down"}">${pct(r.chg)}</span>${call}</button></li>`;
    }).join("");
    $("watchlist").innerHTML = rows;
    $("sheet").innerHTML = state.index.tickers.map((r) =>
      `<button type="button" role="option" data-sym="${r.ticker}"><span>${r.ticker}</span><span class="${r.chg >= 0 ? "up" : "down"}">${pct(r.chg)}</span></button>`).join("");
  }

  function selectSymbol(sym) {
    state.symbol = sym; persist();
    closeSheet();
    render(false);
  }

  function openSheet() { $("sheet").hidden = false; $("symbol-btn").setAttribute("aria-expanded", "true"); const f = $("sheet").querySelector(`[data-sym="${state.symbol}"]`) || $("sheet").querySelector("button"); f && f.focus(); }
  function closeSheet() { if ($("sheet").hidden) return; $("sheet").hidden = true; $("symbol-btn").setAttribute("aria-expanded", "false"); }

  /* ------------------------------------------------------------ wiring */
  function press(selector, attr, value) {
    document.querySelectorAll(selector).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset[attr] === value)));
  }

  function wire() {
    $("watchlist").addEventListener("click", (e) => { const b = e.target.closest("button[data-sym]"); if (b) selectSymbol(b.dataset.sym); });
    $("sheet").addEventListener("click", (e) => { const b = e.target.closest("button[data-sym]"); if (b) { selectSymbol(b.dataset.sym); $("symbol-btn").focus(); } });
    $("sheet").addEventListener("keydown", (e) => {
      const items = [...$("sheet").querySelectorAll("button")];
      const i = items.indexOf(document.activeElement);
      if (e.key === "ArrowDown") { e.preventDefault(); items[Math.min(items.length - 1, i + 1)].focus(); }
      if (e.key === "ArrowUp") { e.preventDefault(); items[Math.max(0, i - 1)].focus(); }
      if (e.key === "Escape") { closeSheet(); $("symbol-btn").focus(); }
    });
    $("symbol-btn").addEventListener("click", () => ($("sheet").hidden ? openSheet() : closeSheet()));
    document.addEventListener("click", (e) => { if (!e.target.closest("#sheet, #symbol-btn")) closeSheet(); });
    document.querySelectorAll("[data-tf]").forEach((b) => b.addEventListener("click", () => { state.tf = b.dataset.tf; press("[data-tf]", "tf", state.tf); persist(); render(false); }));
    document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => { state.view = b.dataset.view; press("[data-view]", "view", state.view); persist(); render(true); }));
    document.querySelectorAll("[data-range]").forEach((b) => b.addEventListener("click", () => { state.range = b.dataset.range; press("[data-range]", "range", state.range); persist(); applyRange(); }));
    $("theme-btn").addEventListener("click", () => {
      state.theme = state.theme === "dark" ? "light" : "dark"; persist(); applyTheme();
      state.chart.applyOptions(chartOptions());
      render(true);
    });
    // Keyboard: left/right arrows switch symbols when focus is on the page body.
    document.addEventListener("keydown", (e) => {
      if (e.target.closest && e.target.closest("button, input, #sheet")) return;
      const list = state.index.tickers.map((r) => r.ticker);
      const i = list.indexOf(state.symbol);
      if (e.key === "ArrowDown") { e.preventDefault(); selectSymbol(list[(i + 1) % list.length]); }
      if (e.key === "ArrowUp") { e.preventDefault(); selectSymbol(list[(i - 1 + list.length) % list.length]); }
    });
  }

  function applyTheme() { document.documentElement.dataset.theme = state.theme; }

  async function main() {
    applyTheme();
    press("[data-tf]", "tf", state.tf); press("[data-view]", "view", state.view); press("[data-range]", "range", state.range);
    try {
      state.index = await getJSON("data/index.json");
    } catch (err) {
      $("status").textContent = "Data not available";
      return;
    }
    if (!state.index.tickers.some((r) => r.ticker === state.symbol)) state.symbol = state.index.tickers[0].ticker;
    renderWatchlist();
    wire();
    $("status").textContent = `Data to ${state.index.last_session} · ${state.index.live_days} live days`;
    await render(false);
  }

  document.addEventListener("DOMContentLoaded", main);
})();
