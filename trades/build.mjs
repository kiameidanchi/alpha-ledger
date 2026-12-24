// Turns this folder and the data files into the finished page, in ../build/trades-site.
//   npm run build                         or, for the tests: node build.mjs <data folder> <output folder>
// The page is written with SPY's forecast and every number already in it, so there is something
// to read before any script runs. The script then draws the chart and answers clicks.
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { buildSync, transformSync } from "esbuild";
import { goodUntil, liveState, stock } from "./src/data.js";
import * as view from "./src/views.js";

const here = new URL(".", import.meta.url), read = (path) => readFileSync(new URL(path, here), "utf8");
const folder = (given, usual) => (given ? pathToFileURL(`${given.replace(/\/$/, "")}/`) : new URL(usual, here));
const DATA = folder(process.argv[2], "../site/trades-data/"), OUT = folder(process.argv[3], "../build/trades-site/"), site = new URL("trades/", OUT);
const BROWSERS = ["chrome87", "safari14", "firefox85"];
const supported = { destructuring: true }; // esbuild rules it out for Safari before 14.1 because of a rare case that isn't used here
const hash = (body) => createHash("sha256").update(body).digest("hex").slice(0, 10);
const allow = (code) => `'sha256-${createHash("sha256").update(code).digest("base64")}'`;

rmSync(OUT, { recursive: true, force: true });
mkdirSync(new URL("assets/", site), { recursive: true });
// Files that can be kept for ever carry a fingerprint in their name.
function publish(name, body) {
  const file = name.replace(/(\.\w+)$/, `.${hash(body)}$1`);
  writeFileSync(new URL(`assets/${file}`, site), body);
  return `assets/${file}`;
}

const font = publish("inter.woff2", readFileSync(new URL("fonts/inter.woff2", here)));
const script = publish("trades.js", buildSync({
  entryPoints: [new URL("src/main.js", here).pathname], bundle: true, write: false, minify: true, format: "iife", target: BROWSERS, supported, logLimit: 5, charset: "utf8", legalComments: "eof",
}).outputFiles[0].text);
const css = transformSync(
  read("style.css")
    .replace(/@light \{([^}]*)\}/, (_, vars) => `@media (prefers-color-scheme: light) { :root:not([data-theme="dark"]) {${vars}} }\n:root[data-theme="light"] {${vars}}`)
    .replace("fonts/inter.woff2", font),
  { loader: "css", minify: true, target: BROWSERS },
).code.trim();

const number = (name) => JSON.parse(readFileSync(new URL(name, DATA), "utf8"));
const index = number("index.json"), recent = number("recent/SPY.json");
const spy = stock(recent), bar = spy.bars[spy.bars.length - 1], live = liveState(index), pill = view.pill(live);
const parts = {
  "pill.on": pill.on ? " live" : "", "pill.title": view.esc(pill.title), "pill.text": view.esc(pill.text),
  legend: view.legend("SPY", "D", bar, spy.ghosts.find((g) => g.time === bar.time)),
  board: view.board(index), cards: view.cards(index, "SPY", spy.next), watchlist: view.watchlist(index, "SPY"),
  sheet: view.sheet(index), stats: view.stats(index), status: view.status(live),
  data: JSON.stringify({ index, recent }).replace(/</g, "\\u003c"),
};
const early = transformSync(read("src/early.js"), { minify: true, target: BROWSERS, supported, define: { __STALE__: String(goodUntil(index)) } }).code.trim();
let html = read("index.html")
  .replace(/\{\{([\w.]+)\}\}/g, (_, name) => { if (!(name in parts)) throw new Error(`nothing for ${name}`); return parts[name]; })
  .replace("/* style.css */", () => css)
  .replaceAll("fonts/inter.woff2", font)
  .replace("src/main.js", script)
  .replace('<script src="src/early.js"></script>', () => `<script>${early}</script>`)
  .replace(/^\s+/gm, "");
writeFileSync(new URL("index.html", site), html);
writeFileSync(new URL("404.html", site), read("404.html").replace(/^\s+/gm, ""));

for (const file of ["mark.svg", "touch.png", "og.jpg"]) cpSync(new URL(file, here), new URL(file, site));
cpSync(new URL("fonts/inter-LICENSE.txt", here), new URL("licenses/inter.txt", site));
cpSync(new URL("node_modules/lightweight-charts/LICENSE", here), new URL("licenses/lightweight-charts.txt", site));
for (const kind of ["record.json", "recent", "history"]) cpSync(new URL(kind, DATA), new URL(`data/${kind}`, site), { recursive: true });

// The addresses of the data files change with their date, so they can be kept for a day.
writeFileSync(new URL("_headers", OUT), `/trades/*
  Strict-Transport-Security: max-age=31536000; includeSubDomains
  X-Content-Type-Options: nosniff
  X-Frame-Options: DENY
  Referrer-Policy: strict-origin-when-cross-origin
  Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=(), usb=(), browsing-topics=()
  Cross-Origin-Opener-Policy: same-origin
  Content-Security-Policy: default-src 'none'; script-src 'self' ${allow(early)}; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'

/trades/assets/*
  Cache-Control: public, max-age=31536000, immutable

/trades/data/*
  Cache-Control: public, max-age=86400
`);
console.log(`${readdirSync(OUT, { recursive: true, withFileTypes: true }).filter((f) => f.isFile()).length} files, data to ${index.last_session}`);
