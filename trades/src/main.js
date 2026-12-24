import { drawCurve, makeChart } from "./chart.js";
import { group, liveState, needsHistory, stock } from "./data.js";
import * as view from "./views.js";

const $ = (id) => document.getElementById(id), all = (query) => document.querySelectorAll(query);
const inline = JSON.parse($("data").textContent);
// The page holds the numbers it was published with, and "data/" has the files that belong to them.
// Once those are out of date, "live/" has the ones from last night.
let index = inline.index, version = index.last_session, folder = "data/", chart = null;
const recent = { [inline.recent.ticker]: Promise.resolve(inline.recent) }, history = {}, stocks = {}, records = {};

// What the visitor chose last time. Only values that still exist are taken over.
const KEY = "trades-ui-v3", state = { symbol: "SPY", frame: "D", view: "forecast", range: "3M", theme: "", layers: { ghost: true, cone: true, conf: true } };
try {
  const saved = JSON.parse(localStorage.getItem(KEY)) ?? {}, on = (name) => [...all(`[data-${name}]`)].map((b) => b.dataset[name]);
  const may = { symbol: index.tickers.map((r) => r.ticker), frame: on("frame"), view: on("view"), range: on("range"), theme: ["light", "dark"] };
  for (const [name, values] of Object.entries(may)) if (values.includes(saved[name])) state[name] = saved[name];
  for (const name of Object.keys(state.layers)) if (typeof saved.layers?.[name] === "boolean") state.layers[name] = saved.layers[name];
} catch { /* nothing saved, or a private window */ }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* private window */ } };

/* ------------------------------------------------------------ data */
async function getJSON(url, wait = 12000) {
  const stop = new AbortController(), timer = setTimeout(() => stop.abort(), wait);
  try {
    const r = await fetch(url, { signal: stop.signal });
    if (!r.ok) throw new Error(r.status);
    return await r.json();
  } finally { clearTimeout(timer); }
}
// A failed download is forgotten, so the next click tries again.
const once = (store, key, load) => (store[key] ??= load().catch((e) => { delete store[key]; throw e; }));
const getRecent = (s) => once(recent, s, () => getJSON(`${folder}recent/${encodeURIComponent(s)}.json?d=${version}`));
const getHistory = (s) => once(history, s, () => getJSON(`${folder}history/${encodeURIComponent(s)}.json?y=${version.slice(0, 4)}`));
const getRecord = () => once(records, "now", () => getJSON(`${folder}record.json?d=${version}`));

async function load(symbol, years) {
  const have = stocks[symbol];
  if (have && (have.complete || !years)) return have;
  const [now, past] = await Promise.all([getRecent(symbol), years ? getHistory(symbol) : null]);
  return (stocks[symbol] = stock(now, past));
}

/* ------------------------------------------------------------ drawing */
let turn = 0, drawn = []; // the stock and the timeframe that are on the screen, while the next one loads
const say = (text) => { if (text) $("status").textContent = text; else $("status").innerHTML = view.status(liveState(index)); };
const isForecast = () => state.view === "forecast" && state.frame === "D";
// Drawing years of prices takes a weak phone a moment, so the button shows that it was pressed first.
const shown = () => new Promise((done) => { requestAnimationFrame(() => setTimeout(done)); setTimeout(done, 100); });

async function render({ keep = false, moved = 0 } = {}) {
  const mine = ++turn, { symbol } = state;
  document.body.dataset.mode = state.view;
  $("board").hidden = state.view !== "board";
  $("record").hidden = state.view !== "record";
  $("chart-area").style.visibility = state.view === "board" || state.view === "record" ? "hidden" : "";
  if (state.view === "record") return renderRecord(mine);
  $("symbol-name").textContent = symbol;
  $("symbol-btn").setAttribute("aria-label", `${symbol}, choose another stock`);
  all("#watchlist button").forEach((b) => b.setAttribute("aria-current", b.dataset.sym === symbol));
  $("tf-note").hidden = !(state.view === "forecast" && state.frame !== "D");
  $("layers").hidden = !isForecast();
  if (chart) await shown();
  if (mine !== turn) return;
  let s;
  const slow = setTimeout(() => mine === turn && say(`Loading ${symbol}`), 400);
  try { s = await load(symbol, needsHistory(state.range)); }
  catch { if (mine === turn) say(`${symbol} couldn't be loaded. Check your connection and pick it again.`); return; }
  finally { clearTimeout(slow); }
  if (mine !== turn) return; // another stock was picked in the meantime
  say();
  $("cards").innerHTML = view.cards(index, symbol, s.next);
  drawn = [symbol, state.frame];
  chart ??= makeChart($("chart"), {
    onHover: (bar, ghost) => { $("legend").innerHTML = view.legend(...drawn, bar, ghost); },
    onEdge: older,
  });
  chart.draw(s, { frame: state.frame, forecast: isForecast(), layers: state.layers, keep, moved });
  if (!keep) chart.range(state.range);
}

let period = "test", eraseCurve = null;
async function renderRecord(mine) {
  let file;
  const slow = setTimeout(() => mine === turn && say("Loading the track record"), 400);
  try { file = await getRecord(); }
  catch { if (mine === turn) say("The track record couldn't be loaded. Check your connection and try again."); return; }
  finally { clearTimeout(slow); }
  if (mine !== turn) return;
  say();
  eraseCurve?.();
  $("record").innerHTML = view.record(file, period);
  const line = file.paper[period];
  eraseCurve = line ? drawCurve($("curve"), line, (i) => { $("paper-keys").innerHTML = view.paperKeys(line, i); }) : null;
}

// Pulling the chart past its oldest day fetches the years before it and stays where you are.
let fetching = false;
async function older() {
  const { symbol, frame } = state, had = stocks[symbol];
  if (fetching || !had || had.complete || $("chart-area").style.visibility) return;
  fetching = true;
  try {
    const full = await load(symbol, true);
    if (state.symbol === symbol && state.frame === frame) await render({ keep: true, moved: group(full.bars, frame).length - group(had.bars, frame).length });
  } catch { /* the recent years stay on the screen */ } finally { fetching = false; }
}

function show() {
  const live = liveState(index), pill = view.pill(live);
  $("live-pill").classList.toggle("live", pill.on);
  $("live-pill").title = pill.title;
  $("live-pill").lastElementChild.textContent = pill.text;
  $("watchlist").innerHTML = view.watchlist(index, state.symbol);
  $("sheet").innerHTML = view.sheet(index);
  $("board").innerHTML = view.board(index);
  $("stat-grid").innerHTML = view.stats(index);
  say();
}

/* ------------------------------------------------------------ controls */
const press = (name) => all(`[data-${name}]`).forEach((b) => b.setAttribute("aria-pressed", b.dataset[name] === state[name]));
function setView(name) {
  state.view = name;
  press("view");
  // The track record has its own address, so it can be sent to somebody.
  window.history.replaceState(null, "", name === "record" ? "#record" : location.pathname + location.search);
}
function pick(symbol, toChart) {
  if (state.view === "record" || (toChart && state.view === "board")) setView("forecast");
  state.symbol = symbol;
  save(); closeSheet(); render();
}
function openSheet() { $("sheet").hidden = false; $("symbol-btn").setAttribute("aria-expanded", "true"); ($("sheet").querySelector(`[data-sym="${state.symbol}"]`) ?? $("sheet").firstElementChild).focus(); }
function closeSheet() { $("sheet").hidden = true; $("symbol-btn").setAttribute("aria-expanded", "false"); }
const theme = () => { if (state.theme) document.documentElement.dataset.theme = state.theme; };
const isLight = () => (state.theme || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark")) === "light";

function wire() {
  const symbolAt = (e) => e.target.closest?.("[data-sym]")?.dataset.sym;
  $("watchlist").addEventListener("click", (e) => symbolAt(e) && pick(symbolAt(e)));
  $("sheet").addEventListener("click", (e) => { if (symbolAt(e)) { pick(symbolAt(e)); $("symbol-btn").focus(); } });
  $("sheet").addEventListener("keydown", (e) => {
    const items = [...$("sheet").children], i = items.indexOf(document.activeElement);
    const to = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: items.length - 1 }[e.key];
    if (to !== undefined) { e.preventDefault(); items[Math.max(0, Math.min(items.length - 1, to))].focus(); }
    if (e.key === "Escape") { closeSheet(); $("symbol-btn").focus(); }
  });
  $("symbol-btn").addEventListener("click", () => ($("sheet").hidden ? openSheet() : closeSheet()));
  document.addEventListener("click", (e) => { if (!e.target.closest("#sheet, #symbol-btn")) closeSheet(); });
  $("board").addEventListener("click", (e) => symbolAt(e) && pick(symbolAt(e), true));
  $("board").addEventListener("keydown", (e) => { if (symbolAt(e) && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); pick(symbolAt(e), true); } });
  // The file is already on its way when the finger or the mouse is over a stock.
  for (const id of ["watchlist", "sheet", "board"]) $(id).addEventListener("pointerover", (e) => { const s = symbolAt(e); if (s) getRecent(s).catch(() => {}); });
  all("[data-frame]").forEach((b) => b.addEventListener("click", () => { state.frame = b.dataset.frame; press("frame"); save(); render(); }));
  all("[data-view]").forEach((b) => b.addEventListener("click", () => {
    setView(b.dataset.view); save();
    render({ keep: Boolean(chart) });
  }));
  document.querySelector('[data-view="record"]').addEventListener("pointerover", () => { getRecord().catch(() => {}); });
  $("record").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-paper]");
    if (!b) return;
    period = b.dataset.paper;
    await render();
    $("record").querySelector('[data-paper][aria-pressed="true"]')?.focus();
  });
  all("[data-range]").forEach((b) => b.addEventListener("click", () => {
    state.range = b.dataset.range; press("range"); save();
    if (needsHistory(state.range) && !stocks[state.symbol]?.complete) render(); else shown().then(() => chart?.range(state.range));
  }));
  all("[data-layer]").forEach((b) => b.addEventListener("click", () => {
    const k = b.dataset.layer;
    state.layers = { ...state.layers, [k]: !state.layers[k] };
    b.setAttribute("aria-pressed", state.layers[k]); save(); render({ keep: true });
  }));
  $("theme-btn").addEventListener("click", () => { state.theme = isLight() ? "dark" : "light"; theme(); save(); chart?.restyle(); render({ keep: true }); });
}

/* ------------------------------------------------------------ start */
theme();
if (location.hash === "#record") state.view = "record";
press("frame"); press("view"); press("range");
all("[data-layer]").forEach((b) => b.setAttribute("aria-pressed", Boolean(state.layers[b.dataset.layer])));
wire();

// Puts last night's numbers in place of the ones this page was published with.
async function renew() {
  const got = await (window.newest ?? getJSON(`live/start.json?s=${encodeURIComponent(state.symbol)}`, 8000).catch(() => null));
  if (!got?.index?.tickers || got.index.last_session <= index.last_session) return false;
  index = got.index; version = index.last_session; folder = "live/";
  for (const store of [recent, history, stocks, records]) for (const key of Object.keys(store)) delete store[key];
  if (got.recent?.next?.as_of === version) recent[got.recent.ticker] = Promise.resolve(got.recent);
  return true;
}
function draw() {
  show();
  document.documentElement.classList.remove("wait");
  return render();
}
if (liveState(index).stale) {
  const renewed = renew();
  // A short wait saves the visitor from seeing old numbers change into new ones.
  Promise.race([renewed.then(() => true), new Promise((done) => setTimeout(done, 1500))]).then((inTime) => {
    draw();
    if (!inTime) renewed.then((changed) => changed && draw());
  });
} else draw();
