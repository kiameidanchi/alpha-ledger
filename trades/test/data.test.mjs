// The numbers: from the data files to what the page shows.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { describe, test } from "node:test";
import { decode, goodUntil, group, liveState, needsHistory, rangeStart, stock } from "../src/data.js";
import * as view from "../src/views.js";

const DATA = new URL("../../site/trades-data/", import.meta.url), json = (name) => JSON.parse(readFileSync(new URL(name, DATA), "utf8"));
const index = json("index.json"), record = json("record.json"), names = index.tickers.map((t) => t.ticker);
const DAY = 86400, near = (a, b, by = 1e-9) => assert.ok(Math.abs(a - b) <= by, `${a} is not ${b}`);
const words = (html) => html.replace(/<[^>]*>/g, " ");
const clean = (html) => { assert.doesNotMatch(html, /undefined|NaN|Infinity|null|\[object/); return html; };

const small = {
  ticker: "TEST", day: [20000, 1, 3], o: [0, 100, -200], h: [500, 1500, 0], l: [-500, 0, -2000], c: [0, 1000, -1000], v: [100, 90, 120],
  from: 1, p: [500, -300], s: [100, 120], r: [null, 25], result: "7-".replace("-", "0"), live: [2],
  next: { day: 20005, date: "2024-10-09", as_of: "2024-10-08", p: 0.52, sigma: 0.01, rel: null, source: "live", cone: { day: [20005, 20006], k: [0.01, 0.014] } },
};

describe("reading a data file", () => {
  test("days and prices are chained", () => {
    const { bars } = decode(small);
    assert.deepEqual(bars.map((b) => b.time / DAY), [20000, 20001, 20004]);
    near(bars[1].close, 101); near(bars[2].close, 101 * 0.99); near(bars[2].low, 101 * 0.98); near(bars[2].before, 101);
  });
  test("a forecast knows its day, its chance and how it turned out", () => {
    const { ghosts } = decode(small);
    assert.deepEqual(ghosts.map((g) => [g.time / DAY, g.live, g.hit, g.in1, g.in2, g.rel]), [[20001, false, true, true, true, null], [20004, true, false, false, false, 0.5025]]);
    near(ghosts[0].p, 0.55); near(ghosts[0].s, 0.01); near(ghosts[0].high, 100 * Math.exp(0.01)); assert.ok(ghosts[0].close > ghosts[0].open && ghosts[1].close < ghosts[1].open);
  });
  test("the years before join on without a jump", () => {
    const past = { ...small, day: [19990, 1, 2], next: undefined }, both = stock(small, past);
    assert.equal(both.bars.length, 6); assert.equal(both.complete, true);
    near(both.bars[3].before, both.bars[2].close);
    assert.equal(both.next.time, 20005 * DAY); assert.equal(both.ghosts.at(-1).next, true);
  });
  test("weeks and months", () => {
    const { bars } = decode(small); // Friday 4, Saturday 5 and Tuesday 8 October 2024
    assert.deepEqual(group(bars, "W").map((b) => new Date(b.time * 1000).toISOString().slice(0, 10)), ["2024-09-30", "2024-10-07"]);
    const [month] = group(bars, "M");
    assert.deepEqual([month.open, month.close, month.volume], [bars[0].open, bars[2].close, 310]);
    near(month.high, Math.max(...bars.map((b) => b.high))); near(month.low, Math.min(...bars.map((b) => b.low)));
  });
  test("ranges", () => {
    const { bars } = stock(json("recent/SPY.json")), first = (range) => new Date(bars[rangeStart(bars, range)].time * 1000).toISOString().slice(0, 10), end = new Date(bars.at(-1).time * 1000);
    assert.equal(first("YTD").slice(0, 7), `${end.getUTCFullYear()}-01`);
    assert.ok(Date.parse(first("3M")) >= end - 92 * DAY * 1000 && Date.parse(first("3M")) < end - 80 * DAY * 1000);
    assert.equal(rangeStart(bars, "ALL"), 0);
    assert.deepEqual(["1Y", "5Y", "ALL"].map(needsHistory), [false, true, true]);
  });
});

describe("the files that are published", () => {
  test("every stock has both files, and they join up with the index", () => {
    for (const kind of ["recent", "history"]) assert.deepEqual(readdirSync(new URL(kind, DATA)).sort(), names.map((n) => `${n}.json`).sort());
    for (const row of index.tickers) {
      const s = stock(json(`recent/${row.ticker}.json`), json(`history/${row.ticker}.json`)), last = s.bars.at(-1);
      assert.ok(s.bars.every((b, i) => i === 0 || b.time > s.bars[i - 1].time), row.ticker);
      assert.ok(s.bars.every((b) => b.low <= Math.min(b.open, b.close) + 1e-6 && b.high >= Math.max(b.open, b.close) - 1e-6), row.ticker);
      assert.equal(new Date(last.time * 1000).toISOString().slice(0, 10), index.last_session);
      near(last.close / last.before - 1, row.chg, 2e-5);
      assert.deepEqual([s.next.date, s.next.p, s.next.sigma], [row.next.date, row.next.p, row.next.sigma]);
    }
  });
  test("the track record is complete", () => {
    assert.deepEqual([...new Set(record.models.map((m) => m.task))].sort(), ["direction", "relative", "var1", "var5"]);
    for (const task of ["direction", "relative", "var1", "var5"]) {
      const rivals = record.models.filter((m) => m.task === task && m.rival);
      assert.equal(rivals.length, 1); assert.deepEqual([rivals[0].vs, rivals[0].state], [0, "baseline"]);
    }
    for (const curve of Object.values(record.paper)) {
      assert.equal(curve.ours.length, curve.day.length); assert.equal(curve.spy.length, curve.day.length);
      assert.deepEqual([curve.ours[0], curve.spy[0]], [10000, 10000]);
      near(curve.ours.at(-1) / 10000 - 1, curve.stats.total_return[0], 1e-4); near(curve.spy.at(-1) / 10000 - 1, curve.stats.total_return[1], 1e-4);
      assert.equal("sharpe" in curve.stats, curve.days >= 150, "no yearly figures from a few days");
    }
  });
});

describe("what the page says", () => {
  test("nothing is missing for any stock", () => {
    for (const name of names) {
      const s = stock(json(`recent/${name}.json`)), g = s.ghosts.at(-2);
      clean(view.cards(index, name, s.next)); clean(view.legend(name, "D", s.bars.at(-1), g)); clean(view.legend(name, "D", s.bars.at(-1), s.ghosts.at(-1)));
    }
    for (const html of [view.watchlist(index, "SPY"), view.sheet(index), view.board(index), view.stats(index), view.record(record, "test"), view.record(record, "live")]) clean(html);
  });
  test("no page shows a price", () => {
    for (const name of names) assert.doesNotMatch(words(view.cards(index, name, null) + view.watchlist(index, name) + view.sheet(index) + view.board(index)), /\$|USD/);
  });
  test("minus signs and zero", () => {
    assert.deepEqual([view.move(-0.0123), view.move(0.0123), view.move(-0.00001), view.move(null), view.plusMinus(0.0123)], ["−1.23%", "+1.23%", "0.00%", "–", "±1.23%"]);
  });
  test("the paper portfolio says plainly when it lost", () => {
    const { test: t } = record.paper, better = { ...record, paper: { test: { ...t, stats: { ...t.stats, total_return: [9, 4] } } } };
    const said = (r) => words(view.record(r, "test")).replace(/\s+/g, " ");
    assert.match(said(record), t.stats.total_return[0] < t.stats.total_return[1] ? /It lost to simply holding/ : /It beat simply holding/);
    assert.match(said(better), /It beat simply holding the S&amp;P 500 \(SPY\): \+900% against \+400%/);
  });
  test("a model that failed is called failed, in the order of its score", () => {
    const kinds = view.record(record, "test").split('<tr class="kind">').slice(1), names = { live: "Live", rejected: "Failed", baseline: "Baseline" };
    ["var1", "var5", "direction", "relative"].forEach((task, k) => {
      const rows = [...kinds[k].matchAll(/<td class="tk">(.*?)<small>(.*?)<\/small><\/td><td class="num">([\d.]+)%?<\/td>.*?<td>(\w+)<\/td><\/tr>/g)], best = k < 2 ? 1 : -1;
      assert.equal(rows.length, record.models.filter((m) => m.task === task).length);
      const scores = rows.map((r) => Number(r[3]));
      assert.deepEqual(scores, [...scores].sort((x, y) => best * (x - y)), task);
      for (const [, model, small, , state] of rows) assert.deepEqual([small, state], Array(2).fill(names[record.models.find((m) => m.task === task && m.model === model).state]), model);
    });
  });
  test("old forecasts never call themselves live", () => {
    const until = goodUntil(index);
    assert.equal(liveState(index, until - 1000).stale, false); assert.equal(liveState(index, until + 1000).stale, true);
    assert.match(view.pill(liveState(index, until + 1000)).text, /^Not updated since /);
    assert.match(view.cards(index, "SPY", stock(json("recent/SPY.json")).next, until + 1000), /<span>past<\/span>/);
    assert.equal(liveState({ ...index, tickers: [] }).stale, true);
  });
  test("names from the files can't bring their own HTML", () => {
    const evil = { ...index, tickers: [{ ...index.tickers[0], ticker: '<img src=x onerror="alert(1)">' }] };
    for (const html of [view.watchlist(evil, "SPY"), view.sheet(evil)]) assert.doesNotMatch(html, /<img/);
    assert.doesNotMatch(view.record({ ...record, models: [{ ...record.models[0], model: "<img src=x>" }, ...record.models] }, "test"), /<img/);
  });
});
