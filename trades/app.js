/* kiameidanchi.com/trades — candles plus alpha-ledger forecasts.
 * Data: the full history ships with the page (data/). Once the alpha-ledger
 * repo is public, newer sessions are fetched from it, so the page keeps itself
 * current without any deploy step. */
(() => {
  "use strict";
  const REMOTE = "https://raw.githubusercontent.com/kiameidanchi/alpha-ledger/main/site/trades-data/";
  const LC = () => window.LightweightCharts;
  const $ = (id) => document.getElementById(id);
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const fmt = (x, d = 2) => (x == null || !isFinite(x) ? "–" : Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }));
  const pct = (x, d = 1, sign = true) => (x == null || !isFinite(x) ? "–" : `${sign && x >= 0 ? "+" : ""}${(100 * x).toFixed(d)}%`);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const DAY = 86400;
  const alpha = (hex, a) => {
    const h = hex.replace("#", "");
    const n = parseInt(h.length === 3 ? h.split("").map((c) => c + c).join("") : h, 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  };

  const saved = (() => { try { return JSON.parse(localStorage.getItem("trades-ui-v2") || "{}"); } catch (_) { return {}; } })();
  const state = {
    symbol: saved.symbol || "SPY", tf: saved.tf || "D", view: saved.view || "forecast", range: saved.range || "3M",
    theme: saved.theme || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark"),
    layers: saved.layers || { ghost: true, cone: true, conf: true },
    data: {}, index: null, remoteOK: false, chart: null, series: {}, bars: [],
  };
  const persist = () => {
    try { localStorage.setItem("trades-ui-v2", JSON.stringify({ symbol: state.symbol, tf: state.tf, view: state.view, range: state.range, theme: state.theme, layers: state.layers })); } catch (_) { /* private mode */ }
  };

  /* ---------------------------------------------------------------- data */
  async function getJSON(url, timeoutMs = 8000) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const r = await fetch(url, { cache: "no-cache", signal: ctl.signal });
      if (!r.ok) throw new Error(`${r.status}`);
      return await r.json();
    } finally { clearTimeout(timer); }
  }

  function mergeSeries(full, recent) {
    // Keep the bundled history up to the remote file's first day, then the remote rows.
    const t0 = recent.t.length ? recent.t[0] : Infinity;
    const keep = full.t.map((t, i) => (t < t0 ? i : -1)).filter((i) => i >= 0);
    const out = {};
    for (const k of Object.keys(full)) out[k] = keep.map((i) => full[k][i]).concat(recent[k] || []);
    return out;
  }

  async function load(sym) {
    if (state.data[sym]) return state.data[sym];
    let d = await getJSON(`data/${encodeURIComponent(sym)}.json`);
    if (state.remoteOK) {
      try {
        const r = await getJSON(`${REMOTE}${encodeURIComponent(sym)}.json`, 5000);
        d = { ticker: d.ticker, candles: mergeSeries(d.candles, r.candles), ghost: mergeSeries(d.ghost, r.ghost), next: r.next || d.next };
      } catch (_) { /* keep bundled */ }
    }
    state.data[sym] = d;
    return d;
  }

  /* ---------------------------------------------------------------- bars */
  const dailyBars = (d) => d.candles.t.map((t, i) => ({ time: t, open: d.candles.o[i], high: d.candles.h[i], low: d.candles.l[i], close: d.candles.c[i], volume: d.candles.v[i] }));

  function aggregate(bars, tf) {
    if (tf === "D") return bars;
    const key = (t) => {
      const dt = new Date(t * 1000);
      if (tf === "M") return Date.UTC(dt.getUTCFullYear(), dt.getUTCMonth(), 1) / 1000;
      return t - ((dt.getUTCDay() + 6) % 7) * DAY;
    };
    const out = [];
    let cur = null;
    for (const b of bars) {
      const k = key(b.time);
      if (!cur || cur.time !== k) { cur = { ...b, time: k }; out.push(cur); }
      else { cur.high = Math.max(cur.high, b.high); cur.low = Math.min(cur.low, b.low); cur.close = b.close; cur.volume += b.volume; }
    }
    return out;
  }

  function ghostBars(d) {
    const g = d.ghost;
    const out = g.t.map((t, i) => ({ time: t, open: g.o[i], high: g.h[i], low: g.l[i], close: g.c[i], p: g.p[i], s: g.s[i], rel: g.rel[i], src: g.src[i], hit: g.hit[i], in1: g.in1[i], in2: g.in2[i] }));
    if (d.next) out.push({ time: d.next.t, open: d.next.o, high: d.next.h, low: d.next.l, close: d.next.c, p: d.next.p, s: d.next.sigma, rel: d.next.rel, src: d.next.source === "live" ? "L" : "B", next: true });
    return out;
  }

  /* ---------------------------------------------------------------- cone primitive */
  class ConePrimitive {
    constructor(points, color) { this.points = points; this.color = color; }
    attached({ chart, series }) { this.chart = chart; this.series = series; }
    detached() { this.chart = null; }
    updateAllViews() {}
    paneViews() {
      return [{
        zOrder: () => "bottom",
        renderer: () => ({
          draw: (target) => {
            if (!this.chart) return;
            const ts = this.chart.timeScale();
            const s = this.series;
            const pts = this.points.map((p) => ({ x: ts.timeToCoordinate(p.time), u1: s.priceToCoordinate(p.u1), l1: s.priceToCoordinate(p.l1), u2: s.priceToCoordinate(p.u2), l2: s.priceToCoordinate(p.l2), m: s.priceToCoordinate(p.mid) }));
            if (pts.some((p) => p.x == null || p.u2 == null || p.l2 == null)) return;
            target.useMediaCoordinateSpace((scope) => { const ctx = scope.context;
              const band = (up, lo, fill) => {
                ctx.beginPath();
                pts.forEach((p, i) => (i ? ctx.lineTo(p.x, p[up]) : ctx.moveTo(p.x, p[up])));
                for (let i = pts.length - 1; i >= 0; i--) ctx.lineTo(pts[i].x, pts[i][lo]);
                ctx.closePath();
                ctx.fillStyle = fill;
                ctx.fill();
              };
              band("u2", "l2", alpha(this.color, 0.12));
              band("u1", "l1", alpha(this.color, 0.26));
              ctx.setLineDash([4, 4]);
              ctx.strokeStyle = alpha(this.color, 0.9);
              ctx.lineWidth = 1;
              ctx.beginPath();
              pts.forEach((p, i) => (i ? ctx.lineTo(p.x, p.m) : ctx.moveTo(p.x, p.m)));
              ctx.stroke();
              ctx.setLineDash([]);
              const last = pts[pts.length - 1];
              ctx.font = `500 12px ${css("--font")}`;
              ctx.textBaseline = "middle";
              // Labels sit right of the cone, or inside its end when the pane is too narrow.
              const room = scope.mediaSize.width - last.x > 30;
              ctx.textAlign = room ? "left" : "right";
              const lx = room ? last.x + 6 : last.x - 4;
              ctx.fillStyle = alpha(this.color, 0.95);
              ctx.fillText("+1σ", lx, last.u1);
              ctx.fillText("−1σ", lx, last.l1);
              ctx.fillStyle = alpha(this.color, 0.6);
              ctx.fillText("+2σ", lx, last.u2);
              ctx.fillText("−2σ", lx, last.l2);
              ctx.textAlign = "left";
            });
          },
        }),
      }];
    }
  }

  /* ---------------------------------------------------------------- chart */
  function chartOptions() {
    return {
      autoSize: true,
      layout: {
        background: { type: "solid", color: css("--bg") }, textColor: css("--muted"), fontFamily: css("--font"), fontSize: 11.5, attributionLogo: true,
        panes: { separatorColor: css("--line"), enableResize: false },
      },
      grid: { vertLines: { color: css("--line-soft") }, horzLines: { color: css("--line-soft") } },
      crosshair: { mode: LC().CrosshairMode.Normal, vertLine: { color: css("--faint"), labelBackgroundColor: css("--raise") }, horzLine: { color: css("--faint"), labelBackgroundColor: css("--raise") } },
      rightPriceScale: { borderColor: css("--line"), scaleMargins: { top: 0.12, bottom: 0.12 } },
      timeScale: { borderColor: css("--line"), rightOffset: 2, minBarSpacing: 0.5 },
      handleScroll: { vertTouchDrag: false },
    };
  }

  function buildChart() {
    if (state.chart) state.chart.remove();
    state.chart = LC().createChart($("chart"), chartOptions());
    state.chart.subscribeCrosshairMove(updateLegend);
    state.chart.timeScale().subscribeVisibleLogicalRangeChange(() => { if (state.label) state.label(); });
  }

  async function renderChart(keepRange) {
    const d = await load(state.symbol);
    if (!state.chart) buildChart();
    const chart = state.chart;
    const prevRange = keepRange ? chart.timeScale().getVisibleLogicalRange() : null;
    for (const s of Object.values(state.series)) chart.removeSeries(s);
    state.series = {};
    state.label = null;
    const forecast = state.view === "forecast" && state.tf === "D";
    $("tf-note").hidden = !(state.view === "forecast" && state.tf !== "D");
    $("layers").hidden = !forecast;

    const bars = aggregate(dailyBars(d), state.tf);
    state.bars = bars;
    const faint = forecast && state.layers.ghost;
    const up = css("--up"), down = css("--down");
    const price = chart.addSeries(LC().CandlestickSeries, {
      upColor: faint ? alpha(up, 0.35) : up, downColor: faint ? alpha(down, 0.35) : down, borderVisible: false,
      wickUpColor: faint ? alpha(up, 0.45) : up, wickDownColor: faint ? alpha(down, 0.45) : down,
      priceLineVisible: true, priceLineColor: css("--faint"), priceLineStyle: 2,
    });
    price.setData(bars.map(({ volume, ...b }) => b));
    state.series.price = price;

    const vol = chart.addSeries(LC().HistogramSeries, { priceFormat: { type: "volume" }, priceScaleId: "", lastValueVisible: false, priceLineVisible: false });
    vol.priceScale().applyOptions({ scaleMargins: { top: 0.86, bottom: 0 } });
    vol.setData(bars.map((b) => ({ time: b.time, value: b.volume, color: alpha(b.close >= b.open ? up : down, forecast ? 0.16 : 0.32) })));
    state.series.vol = vol;

    state.ghostMap = new Map();
    if (forecast) {
      const gb = ghostBars(d);
      for (const b of gb) state.ghostMap.set(b.time, b);
      const gu = css("--g-up"), gd = css("--g-down");
      if (state.layers.ghost) {
        const ghost = chart.addSeries(LC().CandlestickSeries, {
          upColor: "rgba(0,0,0,0)", downColor: "rgba(0,0,0,0)", borderVisible: true, borderUpColor: gu, borderDownColor: gd,
          wickUpColor: gu, wickDownColor: gd, priceLineVisible: false, lastValueVisible: false,
        });
        ghost.setData(gb.map((b) => {
          const item = { time: b.time, open: b.open, high: b.high, low: b.low, close: b.close };
          if (b.next) item.color = alpha(b.p >= 0.5 ? gu : gd, 0.35);
          return item;
        }));
        if (d.next) {
          const up = d.next.p >= 0.5;
          const marker = LC().createSeriesMarkers(ghost, []);
          // The label needs room between the next session and the cone's own labels.
          state.label = () => {
            const room = chart.timeScale().options().barSpacing * (state.layers.cone ? 4 : 9) > 64;
            marker.setMarkers([{ time: d.next.t, position: up ? "aboveBar" : "belowBar", color: up ? gu : gd, shape: up ? "arrowUp" : "arrowDown", text: room ? `Next ${(100 * d.next.p).toFixed(0)}%` : "" }]);
          };
        }
        state.series.ghost = ghost;
      }
      if (d.next && d.next.cone) {
        const lastT = bars[bars.length - 1].time;
        // Whitespace points extend the time axis into the next five sessions.
        const future = chart.addSeries(LC().LineSeries, { lastValueVisible: false, priceLineVisible: false, color: "rgba(0,0,0,0)", crosshairMarkerVisible: false });
        future.setData(d.next.cone.t.filter((t) => t > lastT).map((t) => ({ time: t })));
        state.series.future = future;
        if (state.layers.cone) {
          const base = d.next.base;
          const pts = [{ time: lastT, mid: base, u1: base, l1: base, u2: base, l2: base }].concat(
            d.next.cone.t.map((t, i) => {
              const k = d.next.cone.k[i];
              return { time: t, mid: base, u1: base * Math.exp(k), l1: base * Math.exp(-k), u2: base * Math.exp(2 * k), l2: base * Math.exp(-2 * k) };
            }));
          price.attachPrimitive(new ConePrimitive(pts, css("--cone")));
          // Invisible series so autoscale keeps the whole cone in view.
          const span = chart.addSeries(LC().LineSeries, { lastValueVisible: false, priceLineVisible: false, color: "rgba(0,0,0,0)", crosshairMarkerVisible: false });
          const last = pts[pts.length - 1];
          span.setData([{ time: pts[pts.length - 2].time, value: last.l2 }, { time: last.time, value: last.u2 }]);
          state.series.span = span;
        }
      }
      if (state.layers.conf) {
        const conf = chart.addSeries(LC().HistogramSeries, { priceLineVisible: false, lastValueVisible: false, base: 0, priceFormat: { type: "custom", minMove: 0.1, formatter: (v) => `${v.toFixed(1)}%` } }, 1);
        conf.setData(gb.filter((b) => !b.next).map((b) => ({ time: b.time, value: 100 * (b.p - 0.5), color: alpha(b.hit ? up : down, 0.85) })));
        state.series.conf = conf;
        const panes = chart.panes();
        if (panes[1]) {
          panes[0].setStretchFactor(5);
          panes[1].setStretchFactor(1);
        }
      }
    }
    if (prevRange) chart.timeScale().setVisibleLogicalRange(prevRange);
    else applyRange();
    if (state.label) state.label();
    updateLegend({});
  }

  function applyRange() {
    const bars = state.bars;
    if (!bars.length || !state.chart) return;
    const last = bars[bars.length - 1].time;
    const back = { "1M": 31, "3M": 92, "6M": 183, "1Y": 366, "5Y": 1827 }[state.range];
    let from = bars[0].time;
    if (back) from = last - back * DAY;
    if (state.range === "YTD") from = Date.UTC(new Date(last * 1000).getUTCFullYear(), 0, 1) / 1000;
    let fromIdx = bars.findIndex((b) => b.time >= from);
    if (fromIdx < 0) fromIdx = 0;
    const d = state.data[state.symbol];
    const extra = state.view === "forecast" && state.tf === "D" && d && d.next ? (d.next.cone ? d.next.cone.t.length : 1) : 0;
    state.chart.timeScale().setVisibleLogicalRange({ from: fromIdx, to: bars.length - 1 + extra + 3 });
  }

  /* ---------------------------------------------------------------- legend */
  function updateLegend(param) {
    const bars = state.bars;
    let bar = param && param.time && state.series.price ? param.seriesData.get(state.series.price) : null;
    let t = param && param.time;
    if (!bar && bars.length) { bar = bars[bars.length - 1]; if (!t) t = bar.time; }
    const idx = bars.findIndex((b) => b.time === (bar && bar.time));
    const prev = idx > 0 ? bars[idx - 1] : null;
    const chg = bar && prev ? bar.close / prev.close - 1 : null;
    const cls = chg == null ? "" : chg >= 0 ? "up" : "down";
    let html = "";
    if (bar) {
      html += `<div><span class="sym">${esc(state.symbol)}</span><span class="k">${{ D: "1D", W: "1W", M: "1M" }[state.tf]}</span>` +
        ["O", "H", "L", "C"].map((k, i) => ` <span class="pair"><span class="k">${k}</span><span class="${cls} num">${fmt([bar.open, bar.high, bar.low, bar.close][i])}</span></span>`).join("") +
        ` <span class="${cls} num">${pct(chg, 2)}</span></div>`;
    }
    const g = state.ghostMap && state.ghostMap.get(t);
    if (g) {
      const up = g.p >= 0.5;
      const verdict = g.next ? "next session" : `${g.hit ? "direction right" : "direction wrong"} · ${g.in1 ? "inside 1σ" : g.in2 ? "outside 1σ" : "outside 2σ"}`;
      html += `<div class="row2"><span class="${up ? "g-up" : "g-down"}">Forecast ${up ? "▲" : "▼"} ${(100 * g.p).toFixed(1)}% up</span>` +
        `<span class="k">range</span><span class="num">±${(100 * g.s).toFixed(2)}%</span>` +
        (g.rel != null ? `<span class="k">beats SPY</span><span class="num">${(100 * g.rel).toFixed(0)}%</span>` : "") +
        `<span class="vd"><span class="k">·</span>${g.src === "L" ? "live" : "backtest"} · ${verdict}</span></div>`;
    }
    $("legend").innerHTML = html;
  }

  /* ---------------------------------------------------------------- side cards */
  function rankOf(sym) {
    const rows = ((state.index.leaderboard || {}).next || {}).rows || [];
    const i = rows.findIndex((r) => r.ticker === sym);
    return i >= 0 ? { rank: i + 1, of: rows.length } : null;
  }

  // A forecast is current until its session has closed (21:00 UTC at the latest) and the
  // next night's jobs have had time to replace it. After that nothing here is "live".
  const isStale = (sec) => Date.now() / 1000 > sec + 21 * 3600 + 15 * 3600;
  const dayName = (iso) => new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });

  function yearsOf(bt) {
    return Math.floor((Date.parse(bt.end) - Date.parse(bt.start)) / (365.25 * 864e5));
  }

  function renderCards(d) {
    const n = d.next;
    const t = state.index.tickers.find((x) => x.ticker === state.symbol) || {};
    const gu = css("--g-up"), gd = css("--g-down");
    let html = "";
    if (n) {
      const up = n.p >= 0.5;
      const w = Math.min(50, Math.abs(n.p - 0.5) * 100 * 6);
      const day = new Date(n.t * 1000).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", timeZone: "UTC" });
      const lo1 = n.base * Math.exp(-n.sigma), hi1 = n.base * Math.exp(n.sigma);
      const r = rankOf(state.symbol);
      const bt = state.index.backtest && state.index.backtest.var1;
      // The volatility forecast is the part that works, so it leads.
      html += `<div class="card"><h3><span>Expected move · ${esc(day)}</span><span>${isStale(n.t) ? "past" : n.source === "live" ? "live" : "backtest"}</span></h3>` +
        `<div class="big"><span class="num">±${(100 * n.sigma).toFixed(2)}%</span><small>one standard deviation</small></div>` +
        `<div class="range-bar" aria-hidden="true"><span class="r2"></span><span class="r1"></span><span class="mid"></span></div>` +
        `<div class="range-labels num"><span>${fmt(n.base * Math.exp(-2 * n.sigma))}</span><span>${fmt(lo1)}</span><span>${fmt(n.base)}</span><span>${fmt(hi1)}</span><span>${fmt(n.base * Math.exp(2 * n.sigma))}</span></div>` +
        `<dl class="kv"><dt>1σ band, about 2 days in 3</dt><dd class="num">${fmt(lo1)} – ${fmt(hi1)}</dd>` +
        `<dt>5-day range, ±1σ</dt><dd class="num">±${(100 * (n.cone ? n.cone.k[n.cone.k.length - 1] : n.sigma5 * Math.sqrt(5))).toFixed(1)}%</dd>` +
        `<dt>Made after the close of</dt><dd class="num">${esc(n.as_of)}</dd></dl>` +
        (bt ? `<p class="lead-note">In ${yearsOf(bt)} years of out-of-sample tests, this volatility forecast had ${Math.round(-100 * bt.vs_garch)}% less error than GARCH.</p>` : "") +
        `</div>`;
      html += `<div class="card"><h3><span>Direction</span><span>close to a coin flip</span></h3>` +
        `<div class="big ${up ? "g-up" : "g-down"}">${up ? "▲" : "▼"} ${(100 * n.p).toFixed(1)}%<small>chance of closing higher</small></div>` +
        `<div class="meter" aria-hidden="true"><i style="background:${up ? gu : gd};${up ? `left:50%;width:${w}%` : `left:${50 - w}%;width:${w}%`}"></i><b></b></div>` +
        `<div class="meter-scale"><span>down</span><span>coin flip</span><span>up</span></div>` +
        `<dl class="kv"><dt>Beats SPY</dt><dd class="num">${n.rel == null ? (state.symbol === "SPY" ? "it's the benchmark" : "–") : `${(100 * n.rel).toFixed(1)}%`}${r ? ` · #${r.rank} of ${r.of}` : ""}</dd></dl></div>`;
    } else {
      html += `<div class="card"><h3><span>Next session</span></h3><p>No forecast published yet.</p></div>`;
    }
    html += `<div class="card"><h3><span>${esc(state.symbol)} · last 12 months</span></h3><dl class="kv">` +
      `<dt>Direction calls right</dt><dd class="num">${t.hit_252 == null ? "–" : pct(t.hit_252, 1, false)}</dd>` +
      `<dt>Close inside 1σ range</dt><dd class="num">${t.in1_252 == null ? "–" : pct(t.in1_252, 1, false)} <span style="color:var(--faint)">of 68%</span></dd></dl></div>`;
    $("cards").innerHTML = html;
  }

  function renderWatchlist() {
    $("watchlist").innerHTML = state.index.tickers.map((r) => {
      const n = r.next;
      const upCell = n ? `<span class="num ${n.p >= 0.5 ? "g-up" : "g-down"}">${(100 * n.p).toFixed(0)}%</span>` : "<span>–</span>";
      const relCell = n && n.rel != null ? `<span class="num ${n.rel >= 0.5 ? "g-up" : "g-down"}">${(100 * n.rel).toFixed(0)}%</span>` : "<span>–</span>";
      return `<li><button type="button" role="option" data-sym="${esc(r.ticker)}" aria-selected="${r.ticker === state.symbol}"><span class="sym">${esc(r.ticker)}</span>` +
        `<span class="num">${fmt(r.last)}</span><span class="num ${r.chg >= 0 ? "up" : "down"}">${pct(r.chg, 2)}</span>${upCell}${relCell}</button></li>`;
    }).join("");
    $("sheet").innerHTML = state.index.tickers.map((r) =>
      `<button type="button" role="option" data-sym="${esc(r.ticker)}"><span><b>${esc(r.ticker)}</b></span><span class="num ${r.chg >= 0 ? "up" : "down"}">${pct(r.chg, 2)}</span></button>`).join("");
  }

  /* ---------------------------------------------------------------- leaderboard */
  function dbar(p) {
    const w = Math.min(50, Math.abs(p - 0.5) * 100 * 8);
    const c = p >= 0.5 ? css("--g-up") : css("--g-down");
    return `<span class="dbar" aria-hidden="true"><i style="background:${c};${p >= 0.5 ? `left:50%;width:${w}%` : `left:${50 - w}%;width:${w}%`}"></i><b></b></span>`;
  }

  function renderBoard() {
    const lb = state.index.leaderboard || {};
    const nx = lb.next, ls = lb.last;
    let html = "";
    if (nx) {
      html += `<div class="panel"><header><h3>Next session's ranking</h3><p>Chance that each stock beats the S&amp;P 500 (SPY) next session, made after the close of ${esc(nx.as_of)}. Click a stock to open its chart.</p></header>` +
        `<table class="lb"><thead><tr><th>#</th><th>Stock</th><th>Beats SPY</th><th>Up</th><th>Range</th></tr></thead><tbody>` +
        nx.rows.map((r, i) => `<tr class="clickable" data-sym="${esc(r.ticker)}" tabindex="0"><td class="rank num">${i + 1}</td><td class="tk">${esc(r.ticker)}</td><td class="num">${dbar(r.rel)}${(100 * r.rel).toFixed(1)}%</td><td class="num">${(100 * r.p).toFixed(0)}%</td><td class="num">±${(100 * r.sigma).toFixed(1)}%</td></tr>`).join("") +
        `</tbody></table></div>`;
    }
    if (ls) {
      const fr = (x) => `<span class="${x >= 0 ? "up" : "down"}">${pct(x, 2)}</span>`;
      html += `<div class="panel"><header><h3>How the last ranking did</h3><p>Ranking made after ${esc(ls.as_of)}, scored on ${esc(ls.target)}. ✓ means the stock beat SPY.</p></header>` +
        `<table class="lb"><thead><tr><th>#</th><th>Stock</th><th>Predicted</th><th>Actual</th><th>Beat</th></tr></thead><tbody>` +
        ls.rows.map((r, i) => `<tr class="clickable" data-sym="${esc(r.ticker)}" tabindex="0"><td class="rank num">${i + 1}</td><td class="tk">${esc(r.ticker)}</td><td class="num">${(100 * r.rel).toFixed(1)}%</td><td class="num">${r.ret == null ? "–" : fr(r.ret)}</td><td>${r.beat ? '<span class="up" aria-label="beat SPY">✓</span>' : '<span class="down" aria-label="did not beat SPY">✗</span>'}</td></tr>`).join("") +
        `</tbody></table><div class="foot"><span>Top 5 <b class="num">${pct(ls.top5, 2)}</b></span><span>Bottom 5 <b class="num">${pct(ls.bottom5, 2)}</b></span><span>SPY <b class="num">${pct(ls.spy, 2)}</b></span>` +
        `<span title="Average daily rank correlation between the predicted ranking and actual returns over the last year. Zero means no skill.">Rank skill, 1 year <b class="num">${lb.ic_252 == null ? "–" : lb.ic_252.toFixed(3)}</b> IC</span></div></div>`;
    }
    $("board").innerHTML = html || `<div class="panel"><header><h3>No ranking yet</h3><p>The ranking model's first forecasts appear after its backtest.</p></header></div>`;
  }

  /* ---------------------------------------------------------------- stats */
  function renderStats() {
    const ix = state.index;
    const g = (v, target, label) => `<div class="gauge" aria-hidden="true"><i style="width:${Math.min(100, 100 * (v || 0))}%"></i><b style="left:${100 * target}%"></b></div><div class="t">${label}</div>`;
    const ic = ix.leaderboard && ix.leaderboard.ic_252 != null ? ix.leaderboard.ic_252.toFixed(3) : "–";
    const cards = [
      { k: "Range calibration, ±1σ", v: pct(ix.coverage_1s, 1, false), body: g(ix.coverage_1s, 0.683, "Closes that landed inside the predicted ±1σ range. A calibrated forecast sits near the 68% mark.") },
      { k: "Range calibration, ±2σ", v: pct(ix.coverage_2s, 1, false), body: g(ix.coverage_2s, 0.954, "Inside ±2σ, against a 95% mark. Falling short means fat tails: big surprises come more often than a bell curve says.") },
      { k: "Direction calls right", v: pct(ix.hit_rate, 1, false), body: g(ix.hit_rate, 0.5, "Up or down, next session. The mark is a coin flip. Always guessing \"up\" scores about 53% over the long run.") },
      { k: "Rank skill (IC)", v: ic, body: `<div class="t" style="margin-top:12px">Average daily rank correlation between the leaderboard and what happened next. 0 means no skill. Stock-ranking signals that funds pay for are often around 0.02 to 0.05.</div>` },
    ];
    const bt = ix.backtest;
    const scored = ix.live_scored_days || 0;
    const liveNote = scored < 150 ? ` The live record has ${scored} scored day${scored === 1 ? "" : "s"} so far. It needs about 150 before it means anything.` : "";
    const lead = bt && bt.var1 ? `<div class="stat lead"><div><div class="k">Next-day volatility vs GARCH</div><div class="v num">${pct(bt.var1.vs_garch, 0)}</div></div>` +
      (bt.var5 ? `<div><div class="k">5-day volatility vs GARCH</div><div class="v num">${pct(bt.var5.vs_garch, 0)}</div></div>` : "<div></div>") +
      `<div class="t">The strongest result. Error of the volatility forecast against GARCH(1,1), the industry standard, over ${yearsOf(bt.var1)} years of out-of-sample tests (${bt.var1.start.slice(0, 4)} to ${bt.var1.end.slice(0, 4)}, all 21 stocks). Lower is better.${liveNote}</div></div>` : "";
    $("stat-grid").innerHTML = lead + cards.map((c) => `<div class="stat"><div class="k">${c.k.replace(/σ/g, '<span class="nt">σ</span>')}</div><div class="v num">${c.v}</div>${c.body}</div>`).join("");
  }

  /* ---------------------------------------------------------------- views & wiring */
  async function render(keepRange = false) {
    const board = state.view === "board";
    $("board").hidden = !board;
    document.body.dataset.mode = state.view;
    $("chart-area").style.visibility = board ? "hidden" : "visible";
    $("symbol-name").textContent = state.symbol;
    document.querySelectorAll("#watchlist button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.sym === state.symbol)));
    const d = await load(state.symbol);
    renderCards(d);
    if (board) renderBoard();
    await renderChart(keepRange);
  }

  function press(sel, attr, val) { document.querySelectorAll(sel).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset[attr] === val))); }

  function selectSymbol(sym, toChart = false) {
    state.symbol = sym;
    if (toChart && state.view === "board") { state.view = "forecast"; press("[data-view]", "view", "forecast"); }
    persist(); closeSheet(); render(false);
  }

  function openSheet() { $("sheet").hidden = false; $("symbol-btn").setAttribute("aria-expanded", "true"); ($("sheet").querySelector(`[data-sym="${state.symbol}"]`) || $("sheet").querySelector("button")).focus(); }
  function closeSheet() { if ($("sheet").hidden) return; $("sheet").hidden = true; $("symbol-btn").setAttribute("aria-expanded", "false"); }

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
    $("board").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-sym]"); if (tr) selectSymbol(tr.dataset.sym, true); });
    $("board").addEventListener("keydown", (e) => { const tr = e.target.closest("tr[data-sym]"); if (tr && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); selectSymbol(tr.dataset.sym, true); } });
    document.querySelectorAll("[data-tf]").forEach((b) => b.addEventListener("click", () => { state.tf = b.dataset.tf; press("[data-tf]", "tf", state.tf); persist(); renderChart(false); }));
    document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => { state.view = b.dataset.view; press("[data-view]", "view", state.view); persist(); render(state.view !== "board"); }));
    document.querySelectorAll("[data-range]").forEach((b) => b.addEventListener("click", () => { state.range = b.dataset.range; press("[data-range]", "range", state.range); persist(); applyRange(); }));
    document.querySelectorAll("[data-layer]").forEach((b) => b.addEventListener("click", () => {
      const k = b.dataset.layer; state.layers[k] = !state.layers[k]; b.setAttribute("aria-pressed", String(state.layers[k])); persist(); renderChart(true);
    }));
    $("theme-btn").addEventListener("click", () => { state.theme = state.theme === "dark" ? "light" : "dark"; persist(); applyTheme(); state.chart.applyOptions(chartOptions()); render(true); });
  }

  function applyTheme() { document.documentElement.dataset.theme = state.theme; }

  async function main() {
    applyTheme();
    press("[data-tf]", "tf", state.tf); press("[data-view]", "view", state.view); press("[data-range]", "range", state.range);
    document.querySelectorAll("[data-layer]").forEach((b) => b.setAttribute("aria-pressed", String(!!state.layers[b.dataset.layer])));
    try { state.index = await getJSON("data/index.json"); }
    catch (_) { $("status").textContent = "Data not available"; return; }
    try {
      const remote = await getJSON(`${REMOTE}index.json`, 4000);
      if (remote && remote.last_session >= state.index.last_session) {
        // Fields added after the last daily run: keep the bundled ones until GitHub has them.
        if (remote.backtest === undefined) remote.backtest = state.index.backtest;
        state.index = remote; state.remoteOK = true;
      }
    } catch (_) { /* repo still private, or offline: use the bundled data */ }
    if (!state.index.tickers.some((r) => r.ticker === state.symbol)) state.symbol = state.index.tickers[0].ticker;
    const ix = state.index;
    // "Live since" only once the first live session has closed; before that it's "Live from".
    const started = ix.live_scored_days != null ? ix.live_scored_days > 0 : !!ix.first_live && ix.first_live <= ix.last_session;
    const next = ix.tickers.map((r) => r.next && r.next.date).filter(Boolean).sort().pop();
    const stale = !next || isStale(Date.parse(`${next}T00:00:00Z`) / 1000);
    if (stale) {
      $("live-pill").querySelector("span").textContent = `Not updated since ${dayName(ix.last_session)}`;
      $("live-pill").title = "The newest forecasts couldn't be loaded, so these are old ones";
    } else if (ix.live_days > 0) {
      const pill = $("live-pill");
      const day = ix.first_live ? dayName(ix.first_live) : "";
      pill.classList.toggle("live", started);
      pill.querySelector("span").textContent = day ? `Live ${started ? "since" : "from"} ${day}` : "Live";
      pill.title = started ? "Forecasts published before each session since this date" : "The first live forecast is published and waiting for that session to close";
    }
    $("status").textContent = `Data to ${ix.last_session}${stale ? " · not updated since" : ix.first_live ? ` · live ${started ? "since" : "from"} ${ix.first_live}` : ""}`;
    renderWatchlist();
    renderStats();
    wire();
    await render(false);
  }

  document.addEventListener("DOMContentLoaded", main);
})();
