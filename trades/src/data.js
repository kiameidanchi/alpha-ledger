// The data files hold daily moves in thousandths of a percent, never prices.
// Here they become an index that a chart can draw: 100 is the close before the first day.
const DAY = 86400, EXPECTED = Math.sqrt(2 / Math.PI);
export const last = (list) => list[list.length - 1];

// What a forecast looks like as a candle: it opens at the close before it, leans by the
// expected move and has wicks of one standard deviation.
export function ghost(before, p, s) {
  return { open: before, close: before * Math.exp((2 * p - 1) * s * EXPECTED), high: before * Math.exp(s), low: before * Math.exp(-s) };
}

export function decode(file, start = 100) {
  const bars = [], ghosts = [], live = new Set(file.live);
  let day = 0, level = start;
  file.day.forEach((gap, i) => {
    const before = level, at = (x) => before * (1 + x / 1e5);
    day += gap;
    level = at(file.c[i]);
    const time = day * DAY;
    bars.push({ time, open: at(file.o[i]), high: at(file.h[i]), low: at(file.l[i]), close: level, volume: file.v[i], before });
    const j = i - file.from, result = file.result[j];
    if (j < 0 || result === "-") return;
    const p = 0.5 + file.p[j] / 1e4, s = file.s[j] / 1e4;
    ghosts.push({ time, ...ghost(before, p, s), p, s, rel: file.r[j] === null ? null : 0.5 + file.r[j] / 1e4, live: live.has(i), hit: Boolean(result & 1), in1: Boolean(result & 2), in2: Boolean(result & 4) });
  });
  return { bars, ghosts };
}

// One stock as the page uses it. The file with the years before is only there once it was asked for.
export function stock(recent, history) {
  const past = history ? decode(history) : { bars: [], ghosts: [] };
  const now = decode(recent, last(past.bars)?.close);
  const bars = past.bars.concat(now.bars), ghosts = past.ghosts.concat(now.ghosts), n = recent.next, end = last(bars);
  let next = null;
  if (n) {
    next = { ...n, time: n.day * DAY, cone: { time: n.cone.day.map((d) => d * DAY), k: n.cone.k } };
    ghosts.push({ time: next.time, ...ghost(end.close, n.p, n.sigma), p: n.p, s: n.sigma, rel: n.rel, live: n.source === "live", next: true });
  }
  return { ticker: recent.ticker, bars, ghosts, next, complete: Boolean(history) };
}

// Weekly and monthly candles, each named after its first day.
export function group(bars, frame) {
  if (frame === "D") return bars;
  const key = (t) => {
    const d = new Date(t * 1000);
    return frame === "M" ? Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), 1) / 1000 : t - ((d.getUTCDay() + 6) % 7) * DAY;
  };
  const out = [];
  for (const b of bars) {
    const time = key(b.time), cur = last(out);
    if (cur?.time !== time) out.push({ ...b, time });
    else Object.assign(cur, { high: Math.max(cur.high, b.high), low: Math.min(cur.low, b.low), close: b.close, volume: cur.volume + b.volume });
  }
  return out;
}

// The first bar a range button shows.
export function rangeStart(bars, range) {
  const end = last(bars).time, back = { "1M": 31, "3M": 92, "6M": 183, "1Y": 366, "5Y": 1827 }[range];
  const from = range === "YTD" ? Date.UTC(new Date(end * 1000).getUTCFullYear(), 0, 1) / 1000 : back ? end - back * DAY : -Infinity;
  return Math.max(0, bars.findIndex((b) => b.time >= from));
}
export const needsHistory = (range) => range === "5Y" || range === "ALL";

// A forecast is current until its session has closed (21:00 UTC at the latest) and the nightly
// job has had time to replace it. After that nothing on the page may call itself live.
const PATIENCE = 21 * 3600 + 15 * 3600;
export const isStale = (seconds, now = Date.now()) => now / 1000 > seconds + PATIENCE;
const nextDay = (index) => Date.parse(`${index.tickers.map((r) => r.next?.date).filter(Boolean).sort().pop()}T00:00:00Z`) / 1000 || 0;
export const goodUntil = (index) => (nextDay(index) + PATIENCE) * 1000; // in milliseconds

export function liveState(index, now = Date.now()) {
  const stale = now > goodUntil(index);
  // "Live since" only once the first live session has closed. Before that it's "Live from".
  const started = index.live_scored_days > 0;
  return { stale, started, live: index.live_days > 0, first: index.first_live, last: index.last_session };
}
