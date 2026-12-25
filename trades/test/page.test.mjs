// The finished page in a real browser, with last night's numbers coming from the small program next to it.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join } from "node:path";
import { after, before, beforeEach, describe, test } from "node:test";
import { chromium } from "playwright";
import worker from "../worker.js";

const DATA = new URL("../../site/trades-data/", import.meta.url).pathname, json = (name) => JSON.parse(readFileSync(join(DATA, name), "utf8"));
const index = json("index.json"), DAY = 864e5, day = (iso, by) => new Date(Date.parse(iso) + by * DAY).toISOString().slice(0, 10);
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".json": "application/json", ".woff2": "font/woff2", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg" };
const OLD = "+7.77%"; // yesterday's page says SPY moved by this, which no real file does

// The page as it was published one session ago.
const temp = mkdtempSync(join(tmpdir(), "trades-")), yesterday = join(temp, "data"), next = index.tickers[0].next.date;
cpSync(DATA, yesterday, { recursive: true });
const was = { ...index, last_session: day(index.last_session, -1), tickers: index.tickers.map((t) => ({ ...t, chg: 0.0777, next: { ...t.next, date: day(t.next.date, -1) } })) };
writeFileSync(join(yesterday, "index.json"), JSON.stringify(was));
const spy = json("recent/SPY.json");
writeFileSync(join(yesterday, "recent/SPY.json"), JSON.stringify({ ...spy, next: { ...spy.next, as_of: was.last_session, date: day(next, -1), day: spy.next.day - 1 } }));

let server, base, browser, live, asked;
before(async () => {
  execFileSync("node", [new URL("../build.mjs", import.meta.url).pathname, yesterday, join(temp, "site")]);
  const headers = readFileSync(join(temp, "site/_headers"), "utf8").match(/^\/trades\/\*\n((?: {2}.*\n)+)/)[1].trim().split("\n").map((l) => l.trim().split(/: (.*)/).slice(0, 2));
  const real = globalThis.fetch;
  globalThis.fetch = async (url, options) => {
    const name = String(url).split("/trades-data/")[1]?.replace(/\?.*/, "");
    return name === undefined ? real(url, options) : new Response(readFileSync(join(DATA, name)));
  };
  server = createServer(async (request, response) => {
    asked.push(request.url);
    const path = decodeURIComponent(request.url.replace(/\?.*/, ""));
    if (path.startsWith("/trades/live/")) {
      const r = await live(new Request(`https://kiameidanchi.com${request.url}`));
      response.writeHead(r.status, Object.fromEntries(r.headers));
      return response.end(await r.text());
    }
    const file = join(temp, "site", path.endsWith("/") ? `${path}index.html` : path);
    if (!existsSync(file) || statSync(file).isDirectory()) { response.writeHead(404); return response.end(); }
    response.writeHead(200, { ...Object.fromEntries(headers.filter(([k]) => k !== "Strict-Transport-Security")), "Content-Type": TYPES[extname(file)] });
    response.end(readFileSync(file));
  });
  await new Promise((done) => server.listen(0, "127.0.0.1", done));
  base = `http://127.0.0.1:${server.address().port}`;
  browser = await chromium.launch();
});
after(async () => { await browser?.close(); server?.close(); rmSync(temp, { recursive: true, force: true }); });
beforeEach(() => { asked = []; live = (r) => worker.fetch(r); });

// By default it is the evening after the newest forecast was made, so that one is current and the page is a day old.
async function open({ width = 1280, height = 800, at = `${next}T13:00:00Z`, path = "/trades/", ...options } = {}, prepare) {
  const phone = width < 700, context = await browser.newContext({ viewport: { width, height }, isMobile: phone, hasTouch: phone, ...options }), page = await context.newPage();
  page.problems = [];
  page.on("console", (m) => ["error", "warning"].includes(m.type()) && page.problems.push(m.text()));
  page.on("pageerror", (e) => page.problems.push(e.message));
  page.on("request", (r) => r.url().startsWith(base) || r.url().startsWith("data:") || page.problems.push(`asked somebody else: ${r.url()}`));
  if (options.javaScriptEnabled !== false) await page.clock.install({ time: new Date(at) });
  await prepare?.(page);
  await page.goto(base + path);
  return page;
}
const close = (page) => page.context().close();
const drawn = (page) => page.waitForFunction(() => !document.documentElement.classList.contains("wait") && document.querySelector("#chart canvas"));
const seen = (page) => page.evaluate(() => [...document.querySelectorAll(".num, .pill, .status")].filter((e) => e.checkVisibility({ visibilityProperty: true })).map((e) => e.textContent).join(" | "));

describe("last night's numbers", () => {
  test("take the place of the ones the page was published with, and the old ones are never seen", async () => {
    const page = await open({}, (p) => p.addInitScript(() => {
      window.shown = new Set();
      const look = () => { document.querySelectorAll(".num").forEach((e) => e.checkVisibility({ visibilityProperty: true }) && window.shown.add(e.textContent)); requestAnimationFrame(look); };
      requestAnimationFrame(look);
    }));
    await drawn(page);
    assert.ok(!(await page.evaluate((old) => window.shown.has(old), OLD)), "the old number was on the screen");
    assert.match(await page.innerText("#status"), new RegExp(`^Data to ${index.last_session}`));
    assert.match(await page.innerText("#live-pill"), /^Live since/);
    assert.equal(asked.filter((u) => u.startsWith("/trades/live/")).join(), "/trades/live/start.json?s=SPY", "one question is enough");
    // From here on every other file is a new one too.
    await page.click('#watchlist [data-sym="AAPL"]');
    await page.waitForFunction(() => document.querySelector("#legend .sym")?.textContent === "AAPL");
    await Promise.all([page.waitForResponse(/history\/AAPL/), page.click('[data-range="5Y"]')]);
    assert.deepEqual(asked.filter((u) => /AAPL/.test(u)).map((u) => u.replace(/\?.*/, "")), ["/trades/live/recent/AAPL.json", "/trades/live/history/AAPL.json"]);
    assert.deepEqual(page.problems, []);
    await close(page);
  });
  test("aren't asked for while the page is up to date", async () => {
    const page = await open({ at: `${day(next, -1)}T13:00:00Z` });
    await drawn(page);
    assert.match(await seen(page), /\+7\.77%/);
    assert.deepEqual(asked.filter((u) => u.includes("/live/")), []);
    assert.deepEqual(page.problems, []);
    await close(page);
  });
  for (const [what, how] of [["can't be read", () => new Response('{"error":""}', { status: 502 })], ["are no newer", () => Response.json({ index: was, recent: spy })], ["make no sense", () => Response.json({ hello: "world" })], ["aren't even JSON", () => new Response("<h1>Error 1027</h1>")]]) {
    test(`when they ${what}, the page keeps its own and says how old they are`, async () => {
      live = async () => how();
      const page = await open();
      await drawn(page);
      assert.match(await seen(page), /\+7\.77%/);
      assert.match(await page.innerText("#live-pill"), /^Not updated since/);
      await page.click('#watchlist [data-sym="AAPL"]');
      await page.waitForFunction(() => document.querySelector("#legend .sym")?.textContent === "AAPL");
      assert.ok(asked.includes(`/trades/data/recent/AAPL.json?d=${was.last_session}`));
      assert.deepEqual(page.problems.filter((p) => !/502/.test(p)), []);
      await close(page);
    });
  }
  test("on a slow line the old ones come after a second and a half, then the new ones", async () => {
    let answer;
    live = async (r) => { await new Promise((done) => { answer = done; }); return worker.fetch(r); };
    const page = await open();
    await page.waitForFunction(() => document.documentElement.classList.contains("wait"));
    assert.doesNotMatch(await seen(page), /\+7\.77%/);
    await page.clock.runFor(1600);
    await drawn(page);
    assert.match(await seen(page), /\+7\.77%/);
    answer();
    await page.waitForFunction((d) => document.getElementById("status").textContent.includes(d), index.last_session);
    assert.doesNotMatch(await seen(page), /\+7\.77%/);
    await close(page);
  });
});

describe("while another stock is on its way", () => {
  test("the old numbers never stand under the new name", async () => {
    const page = await open(), symbol = () => page.innerText("#legend .sym");
    await drawn(page);
    let answer;
    live = async (r) => { await new Promise((done) => { answer = done; }); return worker.fetch(r); };
    await page.click('#watchlist [data-sym="NVDA"]');
    const box = await page.locator("#chart").boundingBox();
    for (const x of [0.3, 0.5, 0.7]) {
      await page.mouse.move(box.x + box.width * x, box.y + 200);
      assert.equal(await symbol(), "SPY");
    }
    answer();
    await page.waitForFunction(() => document.querySelector("#legend .sym").textContent === "NVDA");
    assert.equal(await page.getAttribute('#watchlist [aria-current="true"]', "data-sym"), "NVDA");
    assert.equal(await page.getAttribute("#symbol-btn", "aria-label"), "NVDA, choose another stock");
    await close(page);
  });
});

test("a phone set to Persian sees the same dates on the chart as everybody else", async () => {
  const pictures = [];
  for (const locale of ["en-GB", "fa-IR"]) {
    const page = await open({ locale });
    await drawn(page);
    await page.clock.runFor(500);
    pictures.push(await page.locator("#chart").screenshot());
    await close(page);
  }
  assert.ok(pictures[0].length > 10_000 && pictures[0].equals(pictures[1]));
});

describe("for a screen reader", () => {
  test("headings follow on, everything to press has a name, and nothing sits outside a region", async () => {
    const page = await open();
    await drawn(page);
    for (const name of ["forecast", "board", "record"]) {
      await page.click(`[data-view="${name}"]`);
      if (name === "record") await page.waitForSelector("#curve canvas");
      const r = await page.evaluate(() => {
        const shown = (e) => e.checkVisibility({ visibilityProperty: true });
        const levels = [...document.querySelectorAll("h1, h2, h3, h4")].filter(shown).map((e) => Number(e.tagName[1]));
        const ids = [...document.querySelectorAll("[id]")].map((e) => e.id);
        return {
          first: levels[0], jumps: levels.filter((l, i) => i && l > levels[i - 1] + 1),
          unnamed: [...document.querySelectorAll("a, button")].filter((e) => shown(e) && !(e.getAttribute("aria-label") || e.textContent.trim() || e.title) && !e.closest("#chart")).map((e) => e.outerHTML.slice(0, 80)),
          twice: ids.filter((id, i) => ids.indexOf(id) !== i),
          outside: [...document.body.children].filter((e) => !["SCRIPT"].includes(e.tagName) && !e.matches(".app, section[aria-labelledby]")).map((e) => e.tagName),
        };
      });
      assert.deepEqual(r, { first: 1, jumps: [], unnamed: [], twice: [], outside: [] }, name);
    }
    await close(page);
  });
});

describe("without JavaScript", () => {
  test("the forecasts are there to read", async () => {
    const page = await open({ javaScriptEnabled: false });
    const text = await page.innerText("body");
    for (const words of ["one standard deviation", "chance of closing higher", "How good are the forecasts?", "The chart needs JavaScript."]) assert.ok(text.includes(words), words);
    await close(page);
  });
});

describe("every view at every size", () => {
  for (const [width, height] of [[320, 640], [390, 844], [820, 1100], [900, 700], [1040, 700], [1190, 800], [1440, 900]]) for (const colorScheme of ["light", "dark"]) {
    test(`${width} by ${height}, ${colorScheme}`, async () => {
      const page = await open({ width, height, colorScheme });
      await drawn(page);
      for (const name of ["market", "forecast", "board", "record"]) {
        await page.click(`[data-view="${name}"]`);
        if (name === "record") await page.waitForSelector("#curve canvas");
        const r = await page.evaluate(() => ({
          sideways: document.documentElement.scrollWidth - innerWidth, cut: [...document.querySelectorAll(".panel, .seg, .card")].filter((e) => e.checkVisibility() && e.scrollWidth > e.clientWidth + 1).map((e) => `${e.className} ${e.scrollWidth} ${e.clientWidth}`),
          under: [...document.querySelectorAll("#legend .pair, #legend .sym")].filter((e) => [...document.querySelectorAll(".chip")].some((c) => { const [a, b] = [e, c].map((x) => x.getBoundingClientRect()); return b.width && a.right > b.left && a.left < b.right && a.bottom > b.top && a.top < b.bottom; })).map((e) => e.textContent),
          bars: [...document.querySelectorAll(".topbar, .bottombar")].filter((e) => e.scrollWidth > e.clientWidth).map((e) => `${e.className} ${e.scrollWidth} ${e.clientWidth}`),
          small: [...document.querySelectorAll("button, a.tb, .site-foot a")].filter((e) => e.checkVisibility({ visibilityProperty: true }) && e.getBoundingClientRect().height < 24).map((e) => e.textContent.trim()),
        }));
        assert.deepEqual(r, { sideways: 0, cut: [], under: [], bars: [], small: [] }, name);
      }
      assert.deepEqual(page.problems, []);
      await close(page);
    });
  }
});

// The cards alone fill the column of a low laptop window. The list used to be squeezed into a few pixels under them.
test("on low windows every stock in the list can be reached and picked", async () => {
  for (const height of [600, 650, 750, 850, 950]) {
    const page = await open({ width: 1366, height });
    await drawn(page);
    const last = page.locator("#watchlist [data-sym]").last();
    await last.scrollIntoViewIfNeeded();
    const room = await page.evaluate(() => {
      const list = document.getElementById("watchlist").getBoundingClientRect(), side = document.querySelector(".side").getBoundingClientRect();
      return Math.min(list.bottom, side.bottom) - Math.max(list.top, side.top);
    });
    assert.ok(room > 200, `${height}: only ${Math.round(room)} pixels of the list to look at`);
    await last.click();
    await page.waitForFunction((name) => document.querySelector("#legend .sym").textContent === name, await last.getAttribute("data-sym"));
    await close(page);
  }
});

test("a button shows that it was pressed before the chart starts to work", async () => {
  const page = await open({ width: 360, height: 740 });
  await page.evaluate(() => { window.work = []; new PerformanceObserver((l) => window.work.push(...l.getEntries().map((e) => e.processingEnd - e.processingStart))).observe({ type: "event", durationThreshold: 16 }); });
  await (await page.context().newCDPSession(page)).send("Emulation.setCPUThrottlingRate", { rate: 4 });
  for (const button of ['[data-range="ALL"]', '[data-frame="W"]', '[data-frame="D"]', '[data-view="board"]', '[data-view="forecast"]']) {
    await page.tap(button);
    await page.waitForTimeout(700);
    const longest = await page.evaluate(() => Math.max(0, ...window.work.splice(0)));
    assert.ok(longest < 35, `${button} kept the phone busy for ${longest.toFixed(0)} ms before anything could change`);
  }
  await page.context().close();
});

describe("the track record", () => {
  test("has its own address", async () => {
    const page = await open({ path: "/trades/#record" });
    await page.waitForSelector("#curve canvas");
    assert.match(await page.innerText("#record"), /Paper portfolio[\s\S]+Every model tried/);
    assert.equal(await page.isVisible(".side"), false);
    await page.click('[data-view="market"]');
    assert.equal(new URL(page.url()).hash, "");
    await page.click('[data-view="record"]');
    assert.equal(new URL(page.url()).hash, "#record");
    assert.deepEqual(page.problems, []);
    await close(page);
  });
  test("switches between the backtest and the live record, and follows the mouse", async () => {
    const page = await open({ path: "/trades/#record" }), keys = () => page.innerText("#paper-keys");
    await page.waitForSelector("#curve canvas");
    const end = await keys(), box = await page.locator("#curve").boundingBox();
    await page.mouse.move(box.x + box.width * 0.4, box.y + 100);
    await page.waitForFunction((t) => document.getElementById("paper-keys").innerText !== t, end);
    assert.match(await keys(), /^\d+ \w+ 20\d\d\s+Portfolio \$[\d,]+\s+SPY \$[\d,]+$/);
    await page.mouse.move(5, 5);
    await page.waitForFunction((t) => document.getElementById("paper-keys").innerText === t, end);
    await page.focus('[data-paper="live"]'); await page.keyboard.press("Enter");
    await page.waitForFunction(() => /too short to mean anything/.test(document.getElementById("record").innerText));
    assert.equal(await page.evaluate(() => document.activeElement.dataset.paper), "live", "the keyboard keeps its place");
    assert.deepEqual(page.problems, []);
    await close(page);
  });
  test("picking a stock goes back to its chart", async () => {
    const page = await open({ path: "/trades/#record" });
    await page.waitForSelector("#curve canvas");
    await page.click("#symbol-btn"); await page.click('#sheet [data-sym="NVDA"]');
    await page.waitForFunction(() => document.querySelector("#legend .sym")?.textContent === "NVDA");
    assert.deepEqual([await page.isVisible("#record"), await page.isVisible(".side"), new URL(page.url()).hash], [false, true, ""]);
    await close(page);
  });
  test("says so when it can't be loaded, and the next try works", async () => {
    const page = await open();
    await drawn(page);
    live = async () => new Response("", { status: 502 });
    await page.click('[data-view="record"]');
    await page.waitForFunction(() => /couldn't be loaded/.test(document.getElementById("status").textContent));
    live = (r) => worker.fetch(r);
    await page.click('[data-view="record"]');
    await page.waitForSelector("#curve canvas");
    await close(page);
  });
});

describe("what a visitor chose", () => {
  test("is still there next time", async () => {
    const page = await open();
    await drawn(page);
    await page.click("#theme-btn"); await page.click('#watchlist [data-sym="TSLA"]'); await page.click('[data-range="1Y"]');
    const theme = await page.evaluate(() => document.documentElement.dataset.theme);
    asked = [];
    await page.reload();
    await drawn(page);
    assert.deepEqual([await page.innerText("#symbol-name"), await page.getAttribute('[data-range="1Y"]', "aria-pressed"), await page.evaluate(() => document.documentElement.dataset.theme)], ["TSLA", "true", theme]);
    assert.ok(asked.includes("/trades/live/start.json?s=TSLA"), "the stock comes with the first answer");
    assert.deepEqual(page.problems, []);
    await close(page);
  });
  test("a damaged memory doesn't break the page", async () => {
    const page = await open({}, (p) => p.addInitScript(() => localStorage.setItem("trades-ui-v3", '{"symbol":"NOPE","view":7,"layers":null,"range":"x"}')));
    await drawn(page);
    assert.equal(await page.innerText("#symbol-name"), "SPY");
    assert.deepEqual(page.problems.filter((p) => !/404/.test(p)), []);
    await close(page);
  });
});
