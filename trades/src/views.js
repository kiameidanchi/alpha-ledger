// Every part of the page that is made of text and numbers. The build uses these functions to
// write the finished page, and the browser uses the same ones when you pick another stock.
import { isStale, last as end } from "./data.js";

const dash = "–";
const known = (x) => x !== null && x !== undefined && Number.isFinite(x);
export const pct = (x, digits = 1) => (known(x) ? `${(100 * x).toFixed(digits)}%` : dash);
export function move(x, digits = 2) {
  if (!known(x)) return dash;
  const size = Math.abs(100 * x).toFixed(digits);
  return `${Number(size) === 0 ? "" : x < 0 ? "−" : "+"}${size}%`; // a move of nothing has no sign
}
export const plusMinus = (x, digits = 2) => (known(x) ? `±${(100 * x).toFixed(digits)}%` : dash);
export const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const signed = (x) => x.toFixed(3).replace("-", "−");
const upDown = (x) => (x >= 0 ? "up" : "down");
const lean = (p) => (p >= 0.5 ? "g-up" : "g-down");
const inUTC = (value, options) => new Date(value).toLocaleDateString("en-GB", { timeZone: "UTC", ...options });
export const dayName = (iso) => inUTC(`${iso}T00:00:00Z`, { day: "numeric", month: "short" });

// A bar that grows left or right from the middle, for chances around 50%.
function around(p, times) {
  const w = Math.min(50, Math.abs(p - 0.5) * 100 * times).toFixed(1);
  return `<i class="${lean(p)}" style="${p >= 0.5 ? "left" : "right"}:50%;width:${w}%"></i><b></b>`;
}

export function rankOf(index, symbol) {
  const rows = index.leaderboard?.next?.rows ?? [], i = rows.findIndex((r) => r.ticker === symbol);
  return i < 0 ? null : { rank: i + 1, of: rows.length };
}
const yearsOf = (bt) => Math.floor((Date.parse(bt.end) - Date.parse(bt.start)) / (365.25 * 864e5));

export function cards(index, symbol, next, now) {
  const year = index.tickers.find((r) => r.ticker === symbol) ?? {};
  let html = "";
  if (next) {
    const s = next.sigma, bt = index.backtest?.var1, rank = rankOf(index, symbol);
    const state = isStale(next.day * 86400, now) ? "past" : next.source === "live" ? "live" : "backtest";
    // The volatility forecast is the part that works, so it leads.
    html += `<div class="card"><h2><span>Expected move · ${inUTC(next.day * 864e5, { weekday: "short", day: "numeric", month: "short" })}</span><span>${state}</span></h2>` +
      `<div class="big"><span class="num">${plusMinus(s)}</span><small>one standard deviation</small></div>` +
      `<div class="range-bar" aria-hidden="true"><span class="r2"></span><span class="r1"></span><span class="mid"></span></div>` +
      `<div class="range-labels num" aria-hidden="true"><span>${move(-2 * s)}</span><span>${move(-s)}</span><span>0%</span><span>${move(s)}</span><span>${move(2 * s)}</span></div>` +
      `<dl class="kv"><dt>Closes inside it</dt><dd>about 2 days in 3</dd>` +
      `<dt>5-day range, ±1σ</dt><dd class="num">${plusMinus(end(next.cone.k), 1)}</dd>` +
      `<dt>Made after the close of</dt><dd class="num">${esc(next.as_of)}</dd></dl>` +
      (bt ? `<p class="lead-note">In ${yearsOf(bt)} years of out-of-sample tests, this volatility forecast had ${Math.round(-100 * bt.vs_garch)}% less error than GARCH.</p>` : "") + `</div>`;
    html += `<div class="card"><h2><span>Direction</span><span>close to a coin flip</span></h2>` +
      `<div class="big ${lean(next.p)}">${next.p >= 0.5 ? "▲" : "▼"} ${pct(next.p)}<small>chance of closing higher</small></div>` +
      `<div class="meter" aria-hidden="true">${around(next.p, 6)}</div><div class="meter-scale" aria-hidden="true"><span>down</span><span>coin flip</span><span>up</span></div>` +
      `<dl class="kv"><dt>Beats SPY</dt><dd class="num">${known(next.rel) ? pct(next.rel) : symbol === "SPY" ? "it's the benchmark" : dash}${rank ? ` · #${rank.rank} of ${rank.of}` : ""}</dd></dl></div>`;
  } else html += `<div class="card"><h2><span>Next session</span></h2><p>No forecast published yet.</p></div>`;
  return html + `<div class="card"><h2><span>${esc(symbol)} · last 12 months</span></h2><dl class="kv">` +
    `<dt>Direction calls right</dt><dd class="num">${pct(year.hit_252)}</dd>` +
    `<dt>Close inside 1σ range</dt><dd class="num">${pct(year.in1_252)} <span class="faint">of 68%</span></dd></dl></div>`;
}

export function watchlist(index, symbol) {
  return index.tickers.map((r) => {
    const n = r.next, chance = (p) => (known(p) ? `<span class="num ${lean(p)}">${pct(p, 0)}</span>` : `<span>${dash}</span>`);
    return `<li><button type="button" data-sym="${esc(r.ticker)}" aria-current="${r.ticker === symbol}"><span class="sym">${esc(r.ticker)}</span>` +
      `<span class="num ${upDown(r.chg)}">${move(r.chg)}</span><span class="num">${plusMinus(n?.sigma, 1)}</span>${chance(n?.p)}${chance(n?.rel)}</button></li>`;
  }).join("");
}

export const sheet = (index) => index.tickers.map((r) =>
  `<button type="button" data-sym="${esc(r.ticker)}"><b>${esc(r.ticker)}</b><span class="num ${upDown(r.chg)}">${move(r.chg)}</span></button>`).join("");

export function board(index) {
  const { next, last, ic_252: skill } = index.leaderboard ?? {};
  const row = (r, i, cells) => `<tr class="clickable" data-sym="${esc(r.ticker)}" tabindex="0"><td class="rank num">${i + 1}</td><td class="tk">${esc(r.ticker)}</td>${cells}</tr>`;
  let html = "";
  if (next) {
    html += `<div class="panel"><header><h2>Next session's ranking</h2><p>Chance that each stock beats the S&amp;P 500 (SPY) next session, made after the close of ${esc(next.as_of)}. Click a stock to open its chart.</p></header>` +
      `<table class="lb"><thead><tr><th>#</th><th>Stock</th><th>Beats SPY</th><th>Up</th><th>Range</th></tr></thead><tbody>` +
      next.rows.map((r, i) => row(r, i, `<td class="num"><span class="dbar" aria-hidden="true">${around(r.rel, 8)}</span>${pct(r.rel)}</td><td class="num">${pct(r.p, 0)}</td><td class="num">${plusMinus(r.sigma, 1)}</td>`)).join("") + `</tbody></table></div>`;
  }
  if (last) {
    const beat = (yes) => (yes ? '<span class="up" role="img" aria-label="beat SPY">✓</span>' : '<span class="down" role="img" aria-label="did not beat SPY">✗</span>');
    html += `<div class="panel"><header><h2>How the last ranking did</h2><p>Ranking made after ${esc(last.as_of)}, scored on ${esc(last.target)}. ✓ means the stock beat SPY.</p></header>` +
      `<table class="lb"><thead><tr><th>#</th><th>Stock</th><th>Predicted</th><th>Actual</th><th>Beat</th></tr></thead><tbody>` +
      last.rows.map((r, i) => row(r, i, `<td class="num">${pct(r.rel)}</td><td class="num ${upDown(r.ret)}">${move(r.ret)}</td><td>${beat(r.beat)}</td>`)).join("") +
      `</tbody></table><div class="foot"><span>Top 5 <b class="num">${move(last.top5)}</b></span><span>Bottom 5 <b class="num">${move(last.bottom5)}</b></span><span>SPY <b class="num">${move(last.spy)}</b></span>` +
      `<span title="Average daily rank correlation between the predicted ranking and actual returns over the last year. Zero means no skill.">Rank skill, 1 year <b class="num">${known(skill) ? signed(skill) : dash}</b> IC</span></div></div>`;
  }
  return html || `<div class="panel"><header><h2>No ranking yet</h2><p>The ranking model's first forecasts appear after its backtest.</p></header></div>`;
}

export function stats(index) {
  const gauge = (v, target, label) => `<div class="gauge" aria-hidden="true"><i style="width:${Math.min(100, 100 * (v || 0)).toFixed(1)}%"></i><b style="left:${(100 * target).toFixed(1)}%"></b></div><div class="t">${label}</div>`;
  const skill = index.leaderboard?.ic_252, bt = index.backtest, scored = index.live_scored_days || 0;
  const parts = [
    ["Range calibration, ±1σ", pct(index.coverage_1s), gauge(index.coverage_1s, 0.683, "Closes that landed inside the predicted ±1σ range. A calibrated forecast sits near the 68% mark.")],
    ["Range calibration, ±2σ", pct(index.coverage_2s), gauge(index.coverage_2s, 0.954, "Inside ±2σ, against a 95% mark. Falling short means fat tails: big surprises come more often than a bell curve says.")],
    ["Direction calls right", pct(index.hit_rate), gauge(index.hit_rate, 0.5, "Up or down, next session. The mark is a coin flip. Always guessing \"up\" scores about 53% over the long run.")],
    ["Rank skill (IC)", known(skill) ? signed(skill) : dash, `<div class="t alone">Average daily rank correlation between the leaderboard and what happened next. 0 means no skill. Stock-ranking signals that funds pay for are often around 0.02 to 0.05.</div>`],
  ];
  const young = scored < 150 ? ` The live record has ${scored} scored day${scored === 1 ? "" : "s"} so far. It needs about 150 before it means anything.` : "";
  const lead = bt?.var1 ? `<div class="stat lead"><div><div class="k">Next-day volatility vs GARCH</div><div class="v num">${move(bt.var1.vs_garch, 0)}</div></div>` +
    (bt.var5 ? `<div><div class="k">5-day volatility vs GARCH</div><div class="v num">${move(bt.var5.vs_garch, 0)}</div></div>` : "<div></div>") +
    `<div class="t">The strongest result. Error of the volatility forecast against GARCH(1,1), the industry standard, over ${yearsOf(bt.var1)} years of out-of-sample tests (${bt.var1.start.slice(0, 4)} to ${bt.var1.end.slice(0, 4)}, all 21 stocks). Lower is better.${young}</div></div>` : "";
  return lead + parts.map(([k, v, body]) => `<div class="stat"><div class="k">${k.replace("σ", '<span class="nt">σ</span>')}</div><div class="v num">${v}</div>${body}</div>`).join("");
}

/* ------------------------------------------------------------ track record */
const TASKS = [
  ["var1", "Next-day volatility", "error, lower is better"],
  ["var5", "5-day volatility", "error, lower is better"],
  ["direction", "Direction", "days called right"],
  ["relative", "Beats SPY", "days called right"],
];
const STATE = { live: "Live", rejected: "Failed", baseline: "Baseline" };
export const dollars = (x) => `$${Math.round(x).toLocaleString("en-US")}`;
const month = (day) => inUTC(day * 864e5, { month: "long", year: "numeric" });

export function record({ paper, models }, period) {
  const curve = paper[period], scored = Math.max(0, ...models.map((m) => m.days));
  const tab = (key, label) => (paper[key] ? `<button type="button" data-paper="${key}" aria-pressed="${key === period}">${label}</button>` : "");
  let html = `<div class="panel paper"><header><h2>Paper portfolio</h2><p>A pretend $10,000 that follows the direction forecasts. It buys at the next open, pays 0.1% on every trade and never bets on a fall. No real money.</p>` +
    `<div class="seg" role="group" aria-label="Which years">${tab("test", "Backtest")}${tab("live", "Live")}</div></header>`;
  if (curve) {
    const [ours, spy] = curve.stats.total_return;
    html += `<p class="said">${period === "test"
      ? `It ${ours < spy ? "lost to" : "beat"} simply holding the S&amp;P 500 (SPY): <b class="num">${move(ours, 0)}</b> against <b class="num">${move(spy, 0)}</b> since ${month(curve.day[0])}.`
      : `<b class="num">${move(ours)}</b> against <b class="num">${move(spy)}</b> for holding SPY, after ${curve.days} day${curve.days === 1 ? "" : "s"}. That's too short to mean anything yet.`}</p>` +
      `<div class="keys" id="paper-keys">${paperKeys(curve, curve.day.length - 1)}</div><div class="curve" id="curve" role="img" aria-label="Value of the paper portfolio against holding SPY"></div>`;
    const rows = [["cagr", "Growth a year", (x) => move(x, 1)], ["ann_vol", "Yearly swings", (x) => plusMinus(x, 1)], ["max_drawdown", "Deepest fall", (x) => move(x, 0)], ["sharpe", "Sharpe ratio", (x) => x.toFixed(2)]].filter(([k]) => curve.stats[k]);
    if (rows.length) html += `<table class="lb rows"><thead><tr><th><span class="vh">Measure</span></th><th>Portfolio</th><th>SPY</th></tr></thead><tbody>` +
      rows.map(([k, label, show]) => `<tr><td>${label}</td>${curve.stats[k].map((x) => `<td class="num">${show(x)}</td>`).join("")}</tr>`).join("") + `</tbody></table>`;
  }
  html += `</div><div class="panel"><header><h2>Every model tried</h2><p>Each one was tested on years it hadn't seen, 2013 to 2026, and goes live only if it clearly beats the baseline. The ones that failed are still scored every day.${scored < 150 ? ` Live scores cover ${scored} day${scored === 1 ? "" : "s"} so far and need about 150.` : ""}</p></header>` +
    `<table class="lb rows models"><thead><tr><th>Model</th><th>Backtest</th><th>Against baseline</th><th>Live</th><th>Status</th></tr></thead>`;
  for (const [task, name, what] of TASKS) {
    const share = task === "direction" || task === "relative", score = (x) => (share ? pct(x) : known(x) ? x.toFixed(3) : dash);
    const rows = models.filter((m) => m.task === task).sort((a, b) => (share ? b.test - a.test : a.test - b.test));
    const against = (m) => (m.rival ? "" : share ? move(m.vs, 1).replace("%", " pts") : move(m.vs, 0));
    const good = (m) => (m.rival || Math.abs(m.vs) < 0.0005 ? "" : (share ? m.vs > 0 : m.vs < 0) ? "up" : "down");
    html += `<tbody><tr class="kind"><th colspan="5" scope="rowgroup">${name}<small>${what}</small></th></tr>` +
      rows.map((m) => `<tr class="${m.state}"><td class="tk">${esc(m.model)}<small>${STATE[m.state] ?? ""}</small></td><td class="num">${score(m.test)}</td><td class="num ${good(m)}">${against(m)}</td><td class="num">${score(m.live)}</td><td>${STATE[m.state] ?? ""}</td></tr>`).join("") + `</tbody>`;
  }
  return html + `</table></div>`;
}
// The line over the portfolio's chart: both values on one day.
export function paperKeys(curve, i) {
  let day = 0;
  for (let j = 0; j <= i; j++) day += curve.day[j];
  return `<span class="num">${inUTC(day * 864e5, { day: "numeric", month: "short", year: "numeric" })}</span><span class="ours"><i></i>Portfolio <b class="num">${dollars(curve.ours[i])}</b></span><span class="spy"><i></i>SPY <b class="num">${dollars(curve.spy[i])}</b></span>`;
}

// The two lines over the chart: the day's candle against the close before it, and what was forecast.
export function legend(symbol, frame, bar, g) {
  if (!bar) return "";
  const cls = upDown(bar.close - bar.before), from = (x) => move(x / bar.before - 1);
  // The spaces between the parts are for screen readers, which would read "SPY1D" without them.
  let html = `<div><span class="sym">${esc(symbol)}</span> <span class="k">${{ D: "1D", W: "1W", M: "1M" }[frame]}</span>` +
    [["O", bar.open], ["H", bar.high], ["L", bar.low], ["C", bar.close]].map(([k, x]) => ` <span class="pair"><span class="k">${k}</span> <span class="${cls} num">${from(x)}</span></span>`).join("") + `</div>`;
  if (g) {
    const verdict = g.next ? "next session" : `${g.hit ? "direction right" : "direction wrong"} · ${g.in1 ? "inside 1σ" : g.in2 ? "outside 1σ" : "outside 2σ"}`;
    html += `<div class="row2"><span class="${lean(g.p)}">Forecast ${g.p >= 0.5 ? "▲" : "▼"} ${pct(g.p)} up</span> <span class="k">range</span> <span class="num">${plusMinus(g.s)}</span> ` +
      (known(g.rel) ? `<span class="k">beats SPY</span> <span class="num">${pct(g.rel, 0)}</span> ` : "") + `<span class="vd"><span class="k">·</span> ${g.live ? "live" : "backtest"} · ${verdict}</span></div>`;
  }
  return html;
}

export function pill({ stale, started, live, first, last }) {
  if (stale) return { on: false, text: `Not updated since ${dayName(last)}`, title: "The newest forecasts couldn't be loaded, so these are old ones" };
  if (!live) return { on: false, text: "Backtest", title: "Status of the live record" };
  return { on: started, text: first ? `Live ${started ? "since" : "from"} ${dayName(first)}` : "Live", title: started ? "Forecasts published before each session since this date" : "The first live forecast is published and waiting for that session to close" };
}
export const status = ({ stale, started, first, last }) => `Data to ${esc(last)}<span class="more">${stale ? " · not updated since" : first ? ` · live ${started ? "since" : "from"} ${esc(first)}` : ""}</span>`;
