// The program behind kiameidanchi.com/trades/live/: it may pass on the public files and nothing else.
import assert from "node:assert/strict";
import { afterEach, beforeEach, describe, test } from "node:test";
import worker from "../worker.js";

const SOURCE = "https://kiameidanchi.github.io/alpha-ledger/trades-data/", real = globalThis.fetch;
const index = JSON.stringify({ last_session: "2026-12-23", tickers: [{ ticker: "SPY" }, { ticker: "BRK-B" }] });
const FILES = { "index.json": index, "record.json": '{"models":[]}', "recent/SPY.json": '{"ticker":"SPY"}', "recent/BRK-B.json": '{"ticker":"BRK-B"}', "history/SPY.json": '{"ticker":"SPY","day":[]}' };
let asked, broken;
beforeEach(() => {
  asked = []; broken = null;
  globalThis.fetch = async (url, options) => {
    asked.push({ url, options });
    if (broken) return broken();
    const file = FILES[url.replace(SOURCE, "").replace(/\?.*/, "")];
    return new Response(file ?? "<h1>404</h1>", { status: file ? 200 : 404 });
  };
});
afterEach(() => { globalThis.fetch = real; });
const get = (path, options) => worker.fetch(new Request(`https://kiameidanchi.com${path}`, options));

describe("what it passes on", () => {
  test("the start: the index and one stock in one answer", async () => {
    const r = await get("/trades/live/start.json?s=BRK-B");
    assert.deepEqual([r.status, r.headers.get("content-type"), r.headers.get("cache-control")], [200, "application/json; charset=utf-8", "public, max-age=300"]);
    assert.deepEqual(await r.json(), { index: JSON.parse(index), recent: { ticker: "BRK-B" } });
    assert.deepEqual(asked.map((a) => a.url), [`${SOURCE}index.json`, `${SOURCE}recent/BRK-B.json?v=2026-12-23`]);
  });
  test("SPY when no stock is named", async () => assert.equal((await (await get("/trades/live/start.json")).json()).recent.ticker, "SPY"));
  test("single files, kept longer when their address has a date", async () => {
    const today = new Date().toISOString().slice(0, 10), year = today.slice(0, 4);
    for (const [path, age, stamp] of [["record.json", 300, ""], [`record.json?d=${today}`, 86400, `?v=${today}`], [`recent/SPY.json?d=${today}`, 86400, `?v=${today}`], [`history/SPY.json?y=${year}`, 86400, `?v=${year}`]]) {
      asked = [];
      const r = await get(`/trades/live/${path}`);
      assert.deepEqual([r.status, r.headers.get("cache-control")], [200, `public, max-age=${age}`], path);
      assert.equal(asked[0].url, SOURCE + path.replace(/\?.*/, "") + stamp);
      assert.equal(asked[0].options.cf.cacheTtlByStatus["200-299"], age);
    }
  });
  test("a visitor can't fill the cache with made-up dates", async () => {
    for (const d of ["1999-01-01", "2199-01-01", "2026-13-45", "x", "2026-12-23&evil=1", "20261223"]) {
      asked = [];
      await get(`/trades/live/recent/SPY.json?d=${encodeURIComponent(d)}`);
      assert.equal(asked[0].url, `${SOURCE}recent/SPY.json`, d);
    }
  });
});

describe("what it refuses", () => {
  test("every other name, without asking anybody", async () => {
    for (const path of ["/trades/live/", "/trades/live/index", "/trades/live/secret.json", "/trades/live/recent/spy.json", "/trades/live/recent/TOOLONG.json", "/trades/live/recent/A/B.json", "/trades/live/recent%2FSPY.json", "/trades/live/..%2f..%2fREADME.json",
      "/trades/live/recent/../../../x.json", "/trades/live/https://example.com/x.json", "/trades/live//example.com/x.json", "/other/index.json", "/trades/live/recent/SPY.json/x", "/trades/live/start.json?s=../../x", "/trades/live/start.json?s=%3Cscript%3E"]) {
      const r = await get(path);
      assert.deepEqual([r.status, r.headers.get("cache-control"), asked.length], [404, "no-store", 0], path);
      assert.doesNotMatch(await r.text(), /script|example|README/);
    }
  });
  test("a stock that isn't on the list", async () => { assert.equal((await get("/trades/live/start.json?s=ZZZZ")).status, 404); assert.equal(asked.length, 1); });
  test("anything but reading", async () => {
    for (const method of ["POST", "PUT", "DELETE", "OPTIONS"]) assert.deepEqual([(await get("/trades/live/index.json", { method })).status, asked.length], [405, 0], method);
    assert.equal((await get("/trades/live/index.json", { method: "HEAD" })).status, 200);
  });
});

describe("when GitHub has a bad day", () => {
  for (const [what, how] of [["an error", () => new Response("no", { status: 500 })], ["a missing file", () => new Response("no", { status: 404 })], ["being sent elsewhere", () => new Response(null, { status: 301, headers: { location: "https://example.com" } })], ["no answer", () => { throw new TypeError("network"); }], ["half an index", () => new Response('{"last_sess')]]) {
    test(what, async () => {
      broken = how;
      const r = await get("/trades/live/start.json");
      assert.deepEqual([r.status, r.headers.get("cache-control")], [502, "no-store"]);
      assert.deepEqual(await r.json(), { error: "the numbers can't be read right now" });
    });
  }
});
