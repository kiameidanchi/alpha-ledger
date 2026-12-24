// kiameidanchi.com/trades/live/*
//
// The page is published by hand, but its numbers change every night. This little program reads
// them from the files the nightly job puts on GitHub Pages and passes them on, so a visitor's
// browser never talks to anybody but kiameidanchi.com. It has no keys, stores nothing and only
// knows the names below. If it stops, the page falls back to the numbers it was published with.
//
//   live/start.json?s=AAPL           the index and one stock in one answer, for the first drawing
//   live/index.json, live/record.json
//   live/recent/AAPL.json?d=2026-12-24
//   live/history/AAPL.json?y=2026
const SOURCE = "https://kiameidanchi.github.io/alpha-ledger/trades-data/";
const STOCK = /^[A-Z]{1,5}(?:-[A-Z])?$/;
const FILE = /^(?:index|record|(?:recent|history)\/[A-Z]{1,5}(?:-[A-Z])?)$/;
const MINUTES = 60, DAY = 86400;

// Cloudflare keeps a copy near the visitor. A file with a date in its address never changes
// again, so its copy can be old. The others are looked up again after five minutes.
async function read(name, stamp) {
  const r = await fetch(`${SOURCE}${name}.json${stamp ? `?v=${stamp}` : ""}`, {
    cf: { cacheEverything: true, cacheTtlByStatus: { "200-299": stamp ? DAY : 5 * MINUTES, "300-599": -1 } },
    signal: AbortSignal.timeout(8000),
    redirect: "manual",
  });
  if (r.status !== 200) throw new Error(`${name}: ${r.status}`);
  return r.text();
}

function answer(body, seconds, status = 200) {
  return new Response(body, {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": seconds ? `public, max-age=${seconds}` : "no-store",
      "X-Content-Type-Options": "nosniff",
      "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
      "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
      "Cross-Origin-Resource-Policy": "same-origin",
    },
  });
}

// "2026-12-24" or "2026", and only one that can be true. Anything else counts as no date.
function dated(value, now = Date.now()) {
  if (!/^\d{4}(?:-\d\d-\d\d)?$/.test(value ?? "")) return null;
  const at = Date.parse(value.length === 4 ? `${value}-01-01` : value);
  return at <= now + DAY * 1000 && at > now - 400 * DAY * 1000 ? value : null;
}

export default {
  async fetch(request) {
    if (request.method !== "GET" && request.method !== "HEAD") return new Response(null, { status: 405, headers: { Allow: "GET, HEAD" } });
    const { pathname, searchParams: ask } = new URL(request.url);
    const name = pathname.match(/^\/trades\/live\/([\w/-]+)\.json$/)?.[1];
    try {
      if (name === "start") {
        const symbol = ask.get("s") ?? "SPY";
        if (!STOCK.test(symbol)) return answer('{"error":"no such stock"}', 0, 404);
        const index = await read("index"), { last_session: day, tickers } = JSON.parse(index);
        if (!tickers.some((t) => t.ticker === symbol)) return answer('{"error":"no such stock"}', 0, 404);
        return answer(`{"index":${index},"recent":${await read(`recent/${symbol}`, day)}}`, 5 * MINUTES);
      }
      if (!name || !FILE.test(name)) return answer('{"error":"no such file"}', 0, 404);
      const stamp = dated(ask.get("d") ?? ask.get("y"));
      return answer(await read(name, stamp), stamp ? DAY : 5 * MINUTES);
    } catch {
      return answer('{"error":"the numbers can\'t be read right now"}', 0, 502);
    }
  },
};
