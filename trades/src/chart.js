// The chart itself, drawn with TradingView's Lightweight Charts.
import { CandlestickSeries, CrosshairMode, HistogramSeries, LineSeries, PriceScaleMode, createChart, createSeriesMarkers } from "lightweight-charts";
import { group, last, rangeStart } from "./data.js";

const color = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
function alpha(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}
const CLEAR = "rgba(0,0,0,0)";

// The scale writes +2%, or +1.5% when its steps are smaller than one percent. It goes on under
// the lowest candle, where the volume is, but nothing can fall by more than 100%.
const signed = (v, digits) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(digits)}%`;
function scaleLabels(values) {
  const digits = [0, 1, 2].find((d) => values.every((v) => Math.abs(v - Number(v.toFixed(d))) < 1e-6)) ?? 2;
  return values.map((v) => (v < -100 - 1e-6 ? "" : signed(Math.abs(v) < 1e-9 ? 0 : v, digits)));
}
const percent = { type: "custom", minMove: 0.01, formatter: (v) => signed(v, 2), tickmarksFormatter: scaleLabels };

// The shaded fan of the 5-day forecast.
class Cone {
  constructor(points, tint) { Object.assign(this, { points, tint }); }
  attached({ chart, series }) { Object.assign(this, { chart, series }); }
  detached() { this.chart = null; }
  updateAllViews() {}
  // The fan lies under the candles. Its labels lie on top, so the grid doesn't cross them out.
  paneViews() { return ["bottom", "top"].map((z) => ({ zOrder: () => z, renderer: () => ({ draw: (target) => this.draw(target, z === "top") }) })); }
  draw(target, labels) {
    if (!this.chart) return;
    const scale = this.chart.timeScale(), y = (v) => this.series.priceToCoordinate(v);
    const pts = this.points.map((p) => ({ x: scale.timeToCoordinate(p.time), mid: y(0), u1: y(p.up1), l1: y(p.low1), u2: y(p.up2), l2: y(p.low2) }));
    if (pts.some((p) => p.x === null || p.u2 === null || p.l2 === null)) return;
    target.useMediaCoordinateSpace(({ context: c, mediaSize }) => {
      if (labels) return this.label(c, last(pts), mediaSize.width);
      const band = (up, low, strength) => {
        c.beginPath();
        pts.forEach((p) => c.lineTo(p.x, p[up]));
        [...pts].reverse().forEach((p) => c.lineTo(p.x, p[low]));
        c.closePath();
        c.fillStyle = alpha(this.tint, strength);
        c.fill();
      };
      band("u2", "l2", 0.12);
      band("u1", "l1", 0.26);
      c.setLineDash([4, 4]);
      c.strokeStyle = alpha(this.tint, 0.9);
      c.lineWidth = 1;
      c.beginPath();
      pts.forEach((p) => c.lineTo(p.x, p.mid));
      c.stroke();
      c.setLineDash([]);
    });
  }
  // They sit right of the cone, or inside its end when there is no room.
  label(c, end, width) {
    const room = width - end.x > 30, x = room ? end.x + 6 : end.x - 4;
    c.font = `500 12px ${color("--font")}`;
    c.textBaseline = "middle";
    c.textAlign = room ? "left" : "right";
    for (const [text, at, strength] of [["+1σ", end.u1, 0.95], ["−1σ", end.l1, 0.95], ["+2σ", end.u2, 0.6], ["−2σ", end.l2, 0.6]]) {
      c.fillStyle = alpha(this.tint, strength);
      c.fillText(text, x, at);
    }
  }
}

const look = (background = "--bg") => ({
  autoSize: true,
  layout: { background: { type: "solid", color: color(background) }, textColor: color("--muted"), fontFamily: color("--font"), fontSize: 11.5, attributionLogo: true, panes: { separatorColor: color("--line"), enableResize: false } },
  grid: { vertLines: { color: color("--line-soft") }, horzLines: { color: color("--line-soft") } },
  crosshair: { mode: CrosshairMode.Normal, vertLine: { color: color("--faint"), labelBackgroundColor: color("--raise") }, horzLine: { color: color("--faint"), labelBackgroundColor: color("--raise") } },
  rightPriceScale: { borderColor: color("--line"), scaleMargins: { top: 0.12, bottom: 0.12 } },
  timeScale: { borderColor: color("--line"), rightOffset: 2, minBarSpacing: 0.05, enableConflation: true }, // twenty years fit on a phone
  // Without a fixed language, a Persian phone gets months of the Persian calendar on an English page.
  localization: { locale: "en-GB", percentageFormatter: (v) => signed(v, 2), tickmarksPercentageFormatter: scaleLabels },
  handleScroll: { vertTouchDrag: false },
});

export function makeChart(box, { onHover, onEdge }) {
  const chart = createChart(box, look()), time = chart.timeScale();
  const wide = () => box.clientWidth > 600;
  let series = [], bars = [], ghosts = new Map(), extra = 0, label = null, main = null;

  const add = (type, options, pane) => { const s = chart.addSeries(type, { priceLineVisible: false, lastValueVisible: false, ...options }, pane); series.push(s); return s; };
  chart.subscribeCrosshairMove((e) => {
    const at = e.time ?? last(bars)?.time;
    onHover(bars.find((b) => b.time === at) ?? (ghosts.get(at) ? null : last(bars)), ghosts.get(at));
  });
  time.subscribeVisibleLogicalRangeChange((r) => { label?.(); if (r && r.from < -1) onEdge(); });

  // view "forecast" measures everything from the last close, "market" from the left edge of the chart.
  function draw(stock, { frame, forecast, layers, keep, moved = 0 }) {
    const before = keep ? time.getVisibleLogicalRange() : null;
    series.forEach((s) => chart.removeSeries(s));
    series = []; label = null; ghosts = new Map(); extra = 0;
    bars = group(stock.bars, frame);
    const base = last(stock.bars).close, at = forecast ? (v) => 100 * (v / base - 1) : (v) => v;
    const candle = (b) => ({ time: b.time, open: at(b.open), high: at(b.high), low: at(b.low), close: at(b.close) });
    const up = color("--up"), down = color("--down"), quiet = forecast && layers.ghost;

    chart.priceScale("right").applyOptions({ mode: forecast ? PriceScaleMode.Normal : PriceScaleMode.Percentage });
    main = add(CandlestickSeries, {
      upColor: alpha(up, quiet ? 0.35 : 1), downColor: alpha(down, quiet ? 0.35 : 1), wickUpColor: alpha(up, quiet ? 0.45 : 1), wickDownColor: alpha(down, quiet ? 0.45 : 1), borderVisible: false,
      priceLineVisible: true, priceLineColor: color("--faint"), priceLineStyle: 2, lastValueVisible: true, title: forecast && wide() ? "last close" : "", ...(forecast ? { priceFormat: percent } : {}),
    });
    main.setData(bars.map(candle));
    const volume = add(HistogramSeries, { priceFormat: { type: "volume" }, priceScaleId: "" });
    volume.priceScale().applyOptions({ scaleMargins: { top: 0.86, bottom: 0 } });
    volume.setData(bars.map((b) => ({ time: b.time, value: b.volume, color: alpha(b.close >= b.open ? up : down, forecast ? 0.16 : 0.32) })));

    if (forecast) {
      const { next } = stock, gUp = color("--g-up"), gDown = color("--g-down");
      stock.ghosts.forEach((g) => ghosts.set(g.time, g));
      if (layers.ghost) {
        const ghost = add(CandlestickSeries, { upColor: CLEAR, downColor: CLEAR, borderVisible: true, borderUpColor: gUp, borderDownColor: gDown, wickUpColor: gUp, wickDownColor: gDown, priceFormat: percent });
        ghost.setData(stock.ghosts.map((g) => (g.next ? { ...candle(g), color: alpha(g.p >= 0.5 ? gUp : gDown, 0.35) } : candle(g))));
        if (next) {
          const higher = next.p >= 0.5, marker = createSeriesMarkers(ghost, []);
          // The label needs room between the next session and the cone's own labels.
          label = () => {
            const room = time.options().barSpacing * (layers.cone ? 4 : 9) > 64;
            marker.setMarkers([{ time: next.time, position: higher ? "aboveBar" : "belowBar", color: higher ? gUp : gDown, shape: higher ? "arrowUp" : "arrowDown", text: room ? `Next ${(100 * next.p).toFixed(0)}%` : "" }]);
          };
        }
      }
      if (next) {
        const today = last(bars).time, { time: days, k } = next.cone, far = (x) => 100 * (Math.exp(x) - 1);
        extra = days.length;
        // Empty points stretch the time axis over the next five sessions.
        add(LineSeries, { color: CLEAR, crosshairMarkerVisible: false }).setData(days.filter((t) => t > today).map((t) => ({ time: t })));
        if (layers.cone) {
          const points = [{ time: today, up1: 0, low1: 0, up2: 0, low2: 0 }, ...days.map((t, i) => ({ time: t, up1: far(k[i]), low1: far(-k[i]), up2: far(2 * k[i]), low2: far(-2 * k[i]) }))];
          main.attachPrimitive(new Cone(points, color("--cone")));
          // An invisible line keeps the whole cone in view.
          add(LineSeries, { color: CLEAR, crosshairMarkerVisible: false, priceFormat: percent }).setData([{ time: points[points.length - 2].time, value: last(points).low2 }, { time: last(points).time, value: last(points).up2 }]);
        }
      }
      if (layers.conf) {
        add(HistogramSeries, { base: 0, priceFormat: { type: "custom", minMove: 0.1, formatter: (v) => signed(v, 1) } }, 1)
          .setData(stock.ghosts.filter((g) => !g.next).map((g) => ({ time: g.time, value: 100 * (g.p - 0.5), color: alpha(g.hit ? up : down, 0.85) })));
        const panes = chart.panes();
        panes[0].setStretchFactor(5);
        panes[1]?.setStretchFactor(1);
      }
    }
    if (before) time.setVisibleLogicalRange({ from: before.from + moved, to: before.to + moved });
    label?.();
    onHover(last(bars), ghosts.get(last(bars).time));
  }
  return {
    draw,
    range: (name) => time.setVisibleLogicalRange({ from: rangeStart(bars, name), to: bars.length - 1 + extra + (extra && wide() ? 7 : 3) }),
    restyle: () => chart.applyOptions(look()),
  };
}

// The paper portfolio against holding SPY. It always shows the whole time, so it doesn't scroll or zoom.
export function drawCurve(box, { day, ours, spy }, onHover) {
  const base = look("--panel"); // TradingView is named under the page, so its logo isn't needed twice
  const chart = createChart(box, { ...base, layout: { ...base.layout, attributionLogo: false }, handleScroll: false, handleScale: false, crosshair: { ...look().crosshair, horzLine: { visible: false, labelVisible: false } } });
  chart.timeScale().applyOptions({ rightOffset: 0, borderVisible: false });
  chart.priceScale("right").applyOptions({ borderVisible: false, scaleMargins: { top: 0.06, bottom: 0.06 } });
  let at = 0;
  const times = day.map((gap) => (at += gap) * 86400), money = { type: "custom", minMove: 1, formatter: (v) => `$${(v / 1000).toFixed(Math.max(...ours, ...spy) < 12000 ? 2 : 0)}k` };
  for (const [values, options] of [[spy, { color: color("--faint"), lineWidth: 1 }], [ours, { color: color("--accent"), lineWidth: 2 }]]) {
    chart.addSeries(LineSeries, { priceLineVisible: false, lastValueVisible: false, crosshairMarkerRadius: 3, priceFormat: money, ...options }).setData(values.map((value, i) => ({ time: times[i], value })));
  }
  chart.subscribeCrosshairMove((e) => onHover(e.time ? times.indexOf(e.time) : times.length - 1));
  chart.timeScale().fitContent();
  return () => chart.remove();
}
