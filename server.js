#!/usr/bin/env node
/**
 * Home lab control plane — Node runtime.
 * Stdlib only: no npm install, no package.json needed.
 *
 *   node server.js [--port 7777] [--dir .]
 *
 * SECURITY MODEL — read this before changing anything.
 *
 * This process runs shell commands on behalf of a web page. That is a remote
 * code execution primitive if it is built carelessly, so four things hold:
 *
 *   1. ALLOWLIST ONLY. The client sends an id. The id is looked up in
 *      lab.config.json. A command string from the client is never executed,
 *      concatenated, or interpolated. There is deliberately no endpoint that
 *      takes a command.
 *   2. NO SHELL. Every spawn passes an argv array with shell:false. Where a
 *      config entry genuinely needs a pipeline it declares "sh -c" explicitly
 *      as its own argv[0], and that string still comes from the config file
 *      on disk, never from the request.
 *   3. LOOPBACK ONLY. Binds 127.0.0.1. The Host header is validated on every
 *      request, which is what stops DNS rebinding from turning a page you
 *      visit into a shell on this machine.
 *   4. TOKEN ON WRITES. A random token is minted at boot and injected into the
 *      served HTML. Same-origin policy stops any other site from reading it,
 *      so no other site can drive this API.
 *
 * If you ever bind this to 0.0.0.0, you are handing your GPU box to the network.
 */

"use strict";
const http = require("http");
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const { spawn } = require("child_process");

/* ── args ──────────────────────────────────────────────────── */
const argv = process.argv.slice(2);
const arg = (flag, dflt) => {
  const i = argv.indexOf(flag);
  return i >= 0 && argv[i + 1] ? argv[i + 1] : dflt;
};
const PORT = parseInt(arg("--port", "7777"), 10);
const ROOT = path.resolve(arg("--dir", __dirname));
const HOST = "127.0.0.1";
const TOKEN = crypto.randomBytes(24).toString("hex");

/* ── config ────────────────────────────────────────────────── */
let CONFIG;
try {
  CONFIG = JSON.parse(fs.readFileSync(path.join(ROOT, "lab.config.json"), "utf8"));
} catch (e) {
  console.error("Cannot read lab.config.json in " + ROOT + "\n  " + e.message);
  process.exit(1);
}
const PLATFORM = process.platform === "win32" ? "nt" : "posix";
/** A check declaring "platforms" only applies on those. Reporting "sh: not
 *  installed" on Windows is worse than saying plainly that it does not apply. */
const applies = e => !e.platforms || e.platforms.includes(PLATFORM);

const CHECKS = new Map(CONFIG.checks.map(c => [c.id, c]));
const ACTIONS = new Map(CONFIG.actions.map(a => [a.id, a]));

/* ── scaffolds ─────────────────────────────────────────────── */
const SCAFFOLD_DIR = path.join(ROOT, "scaffolds");
function listScaffolds() {
  if (!fs.existsSync(SCAFFOLD_DIR)) return [];
  return fs.readdirSync(SCAFFOLD_DIR, { withFileTypes: true })
    .filter(d => d.isDirectory())
    .map(d => {
      const manifest = path.join(SCAFFOLD_DIR, d.name, "lab.scaffold.json");
      let meta = { id: d.name, name: d.name, runs: [] };
      if (fs.existsSync(manifest)) {
        try { meta = Object.assign(meta, JSON.parse(fs.readFileSync(manifest, "utf8"))); }
        catch (_) {}
      }
      meta.id = d.name;
      meta.installed = fs.existsSync(path.join(ROOT, "workspace", d.name));
      return meta;
    });
}

/* ── verdict rules ─────────────────────────────────────────── */
function cmpVersion(a, b) {
  const pa = String(a).split(".").map(Number), pb = String(b).split(".").map(Number);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const x = pa[i] || 0, y = pb[i] || 0;
    if (x !== y) return x < y ? -1 : 1;
  }
  return 0;
}
function judge(rule, code, out) {
  if (!rule) return { status: code === 0 ? "pass" : "fail", detail: "" };
  const text = out.trim();
  switch (rule.type) {
    case "exit_zero":
      return { status: code === 0 ? "pass" : "fail", detail: code === 0 ? text.split("\n")[0] : "exit " + code };
    case "contains":
      return { status: text.includes(rule.value) ? "pass" : "fail", detail: text.split("\n").slice(-1)[0] || "no output" };
    case "not_contains":
      return { status: !text.includes(rule.value) ? "pass" : "fail", detail: text.split("\n").slice(-1)[0] || "" };
    case "version_gte": {
      const m = text.match(new RegExp(rule.extract || "([0-9.]+)"));
      if (!m) return { status: "fail", detail: "no version in output" };
      const ok = cmpVersion(m[1], rule.value) >= 0;
      return { status: ok ? "pass" : "fail", detail: m[1] + (ok ? "" : " — need " + rule.value + "+") };
    }
    case "numeric_gte": {
      const m = text.match(new RegExp(rule.extract || "([0-9]+)"));
      if (!m) return { status: "fail", detail: "no number in output" };
      const v = Number(m[1]), ok = v >= rule.value;
      return { status: ok ? "pass" : "fail", detail: human(v) + (ok ? "" : " — need " + human(rule.value)) };
    }
    default:
      return { status: "fail", detail: "unknown rule " + rule.type };
  }
}
const human = n => n >= 1e9 ? (n / 2 ** 30).toFixed(1) + " GiB"
  : n >= 1e6 ? (n / 2 ** 20).toFixed(0) + " MiB" : String(n);

/* ── command construction (config-driven, never client-driven) ─ */
/** Expand {image} from the container config, so the tag lives in exactly one
 *  place. Only this token is substituted, and only from the config file - the
 *  client cannot influence what a command expands to. */
/** Resolved once at boot. Scaffolds that run on the host need an interpreter
 *  and cannot know what it is called here - python3 on most Linux, python or
 *  py on Windows. */
const PYTHON = (() => {
  const { spawnSync } = require("child_process");
  for (const c of process.platform === "win32"
      ? ["py", "python", "python3"] : ["python3", "python"]) {
    const r = spawnSync(c, ["-c", "import sys;sys.exit(0 if sys.version_info>=(3,9) else 1)"],
      { shell: false });
    if (r.status === 0) return c;
  }
  return "python3";                     // fail later, with a readable message
})();

function expand(argv) {
  const sub = {
    "{image}": CONFIG.container.image,
    "{base_image}": CONFIG.container.baseImage || CONFIG.container.image,
    "{python}": PYTHON,
  };
  return argv.map(a => typeof a === "string"
    ? a.replace(/\{(image|base_image|python)\}/g, m => sub[m]) : a);
}

/** Docker on Windows takes forward slashes and chokes less often on them than
 *  on backslashes, especially once a path contains a space. */
function dockerPath(p) {
  return process.platform === "win32" ? p.replace(/\\/g, "/") : p;
}

function buildArgv(entry) {
  if (!entry.container) return expand(entry.argv);
  const c = CONFIG.container;
  const ws = path.join(ROOT, "workspace");
  fs.mkdirSync(ws, { recursive: true });
  return ["docker", ...c.runArgs,
    "-v", dockerPath(ws) + ":/workspace", "-w", "/workspace",
    c.image, ...expand(entry.argv)];
}

let imageChecked = null;

/** Is the derived image built? Cached; cleared when a scaffold is installed,
 *  since a build usually follows. */
function imagePresent() {
  if (imageChecked !== null) return imageChecked;
  const { spawnSync } = require("child_process");
  const r = spawnSync("docker", ["image", "inspect", CONFIG.container.image,
    "--format", "{{.Id}}"], { shell: false, timeout: 15000 });
  imageChecked = r.status === 0;
  return imageChecked;
}

/** Docker reports a missing LOCAL-only tag as "pull access denied", which reads
 *  like an auth problem and sends people to docker login. Say what it is. */
function missingImageMessage() {
  return [
    "The training image " + CONFIG.container.image + " has not been built yet.",
    "",
    "Nothing containerised can run until it exists. It is built locally and never",
    "pulled, so Docker reports the missing tag as \"pull access denied\" - that is not",
    "an auth problem and docker login will not help.",
    "",
    "Build it, in the Console tab:",
    "  Control plane -> Step 1 - training image -> Install files, then Build",
    "",
    "About a minute. Pull the base image first if you have not already."
  ];
}

/** True when this entry will start a container from the derived image, whether
 *  through `container: true` or by naming `docker run` itself. Guarding only the
 *  former let the trainer-image verify steps emit the raw, misleading error. */
function needsBuiltImage(entry) {
  if (entry.container) return true;
  const a = entry.argv || [];
  return a[0] === "docker" && a.includes("run") &&
         a.some(x => typeof x === "string" && x.includes("{image}"));
}

function run(entry, { onLine, cwd, onStart } = {}) {
  return new Promise(resolve => {
    if (needsBuiltImage(entry) && !imagePresent()) {
      const msg = missingImageMessage();
      if (onLine) msg.forEach(l => onLine(l));
      return resolve({ status: "fail", code: -1, ms: 0, detail: "image not built",
        output: msg.join("\n") });
    }
    const args = buildArgv(entry);
    const started = Date.now();
    let out = "", killed = false;
    let child;
    try {
      child = spawn(args[0], args.slice(1), {
        cwd: cwd || ROOT,
        shell: false,                      // never a shell we did not name ourselves
        // Own process group, so cancelling reaches grandchildren. Killing only
        // the direct child leaves `sh -c ...` children - and docker containers -
        // running with nothing attached to them.
        detached: process.platform !== "win32",
        windowsHide: true,
        env: Object.assign({}, process.env, { PYTHONUNBUFFERED: "1" })
      });
    } catch (e) {
      if (onLine) onLine("error: " + e.message);
      return resolve({ status: "fail", code: -1, output: String(e.message), ms: 0, detail: "spawn failed" });
    }

    if (onStart) onStart(child);
    const timer = setTimeout(() => { killed = true; killTree(child, "SIGKILL"); },
      entry.timeout || 60000);

    const feed = buf => {
      const s = buf.toString();
      out += s;
      if (out.length > 400000) out = out.slice(-200000);   // cap memory on chatty jobs
      if (onLine) s.split("\n").forEach(l => l !== "" && onLine(l));
    };
    child.stdout.on("data", feed);
    child.stderr.on("data", feed);

    child.on("error", e => {
      clearTimeout(timer);
      const missing = e.code === "ENOENT";
      const msg = missing
        ? args[0] + " is not installed or not on PATH"
        : String(e.message);
      // A stream watcher must be told why, or the job just stops with no reason.
      if (onLine) onLine("error: " + msg);
      resolve({
        status: "fail", code: -1, ms: Date.now() - started,
        output: msg, detail: missing ? "not installed" : "spawn error"
      });
    });
    child.on("close", code => {
      clearTimeout(timer);
      if (killed) return resolve({ status: "fail", code: -9, ms: Date.now() - started,
        output: out, detail: killed === "cancelled" ? "cancelled" : "timed out" });
      const v = judge(entry.verdict, code, out);
      resolve({ status: v.status, detail: v.detail, code, ms: Date.now() - started, output: out });
    });
    child.stdin.end();
  });
}

/* ── jobs ──────────────────────────────────────────────────── */
const jobs = new Map();
let jobSeq = 0;

function startJob(entry, cwd) {
  const id = "j" + (++jobSeq);
  const job = { id, name: entry.name || entry.id, lines: [], done: false, listeners: new Set(), result: null };
  jobs.set(id, job);
  const push = line => {
    job.lines.push(line);
    if (job.lines.length > 2000) job.lines.splice(0, job.lines.length - 2000);
    job.listeners.forEach(fn => fn({ line }));
  };
  push("$ " + buildArgv(entry).join(" "));
  job.cancel = () => {
    if (!job.child || job.done) return false;
    push("^C cancelling");
    // SIGTERM first: an attached `docker run` forwards it and the container
    // shuts down. SIGKILL on the client would orphan the container.
    killTree(job.child, "SIGTERM");
    setTimeout(() => killTree(job.child, "SIGKILL"), 5000);
    return true;
  };
  run(entry, { onLine: push, cwd, onStart: ch => { job.child = ch; } }).then(r => {
    job.done = true; job.result = r;
    job.listeners.forEach(fn => fn({ done: true, status: r.status, code: r.code, ms: r.ms }));
    setTimeout(() => jobs.delete(id), 10 * 60 * 1000);
  });
  return job;
}

/* ── http helpers ──────────────────────────────────────────── */
const MIME = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".md": "text/markdown; charset=utf-8", ".py": "text/plain; charset=utf-8",
  ".txt": "text/plain; charset=utf-8", ".svg": "image/svg+xml" };

function json(res, code, obj) {
  const b = Buffer.from(JSON.stringify(obj));
  res.writeHead(code, { "Content-Type": "application/json", "Content-Length": b.length,
    "Cache-Control": "no-store" });
  res.end(b);
}

/** Guard 3: only loopback Host values are served. Blocks DNS rebinding. */
function hostOk(req) {
  const h = (req.headers.host || "").split(":")[0];
  return h === "127.0.0.1" || h === "localhost" || h === "[::1]" || h === "::1";
}
/** Guard 4: writes need the token minted at boot and injected into the page. */
function tokenOk(req) {
  return req.headers["x-lab-token"] === TOKEN;
}

function serveStatic(res, rel) {
  // Reject traversal explicitly, before resolution. Clients normalise URLs
  // inconsistently, so relying on the resolved-path check alone makes the two
  // runtimes answer differently for the same request.
  if (rel.split(/[\/\\]/).includes("..")) return json(res, 403, { error: "outside root" });
  const full = path.join(ROOT, rel);
  if (!full.startsWith(ROOT + path.sep) && full !== ROOT) return json(res, 403, { error: "outside root" });
  if (!fs.existsSync(full) || fs.statSync(full).isDirectory()) return json(res, 404, { error: "not found" });
  const ext = path.extname(full).toLowerCase();
  let body = fs.readFileSync(full);
  if (ext === ".html") {
    body = Buffer.from(body.toString().replace("</head>",
      '<meta name="lab-token" content="' + TOKEN + '">\n<meta name="lab-runtime" content="node">\n</head>'));
  }
  res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream",
    "Content-Length": body.length, "Cache-Control": "no-store" });
  res.end(body);
}

/** Signal a whole process tree. POSIX gets the negated pid, which addresses the
 *  process group; Windows has no equivalent, so taskkill /T walks the tree. */
function killTree(child, signal) {
  if (!child || child.exitCode !== null) return;
  try {
    if (process.platform === "win32") {
      spawn("taskkill", ["/pid", String(child.pid), "/T", "/F"], { windowsHide: true });
    } else {
      process.kill(-child.pid, signal);
    }
  } catch (_) {
    try { child.kill(signal); } catch (_) {}    // group already gone
  }
}

/** decodeURIComponent throws on malformed input like %ZZ. A bad URL is the
 *  client's mistake, so it should read as 400, not as a server crash. */
function safeDecode(s) {
  try { return decodeURIComponent(s); } catch (_) { return null; }
}

function readBody(req) {
  return new Promise(resolve => {
    let b = "";
    req.on("data", d => { b += d; if (b.length > 1e6) req.destroy(); });
    req.on("end", () => { try { resolve(b ? JSON.parse(b) : {}); } catch (_) { resolve({}); } });
  });
}

/* ── scaffold install ──────────────────────────────────────── */
function copyTree(src, dst) {
  fs.mkdirSync(dst, { recursive: true });
  for (const e of fs.readdirSync(src, { withFileTypes: true })) {
    if (e.name === "__pycache__" || e.name.endsWith(".pyc")) continue;
    const s = path.join(src, e.name), d = path.join(dst, e.name);
    if (e.isDirectory()) copyTree(s, d);
    else fs.copyFileSync(s, d);
  }
}

/* ── routes ────────────────────────────────────────────────── */
const server = http.createServer(async (req, res) => {
  if (!hostOk(req)) return json(res, 403, { error: "loopback only" });

  const url = new URL(req.url, "http://127.0.0.1");
  const p = url.pathname;
  const write = req.method === "POST";
  if (write && Number(req.headers["content-length"] || 0) > 65536)
    return json(res, 413, { error: "body too large" });
  if (write && !tokenOk(req)) return json(res, 403, { error: "bad or missing token" });

  try {
    if (p === "/api/health")
      return json(res, 200, { ok: true, runtime: "node", version: process.version,
        platform: process.platform, root: ROOT, image: CONFIG.container.image,
        baseImage: CONFIG.container.baseImage,
        checks: CHECKS.size, actions: ACTIONS.size });

    if (p === "/api/checks")
      return json(res, 200, { platform: PLATFORM, checks: CONFIG.checks.filter(applies).map(c => ({
        id: c.id, name: c.name, why: c.why, group: c.group,
        optional: !!c.optional, container: !!c.container, remedy: c.remedy,
        cmd: buildArgv(c).join(" ") })) });

    if (p === "/api/actions")
      return json(res, 200, { platform: PLATFORM, actions: CONFIG.actions.filter(applies).map(a => ({
        id: a.id, name: a.name, note: a.note, container: !!a.container })) });

    if (p === "/api/scaffolds")
      return json(res, 200, { scaffolds: listScaffolds() });

    // POST /api/check/<id>
    if (write && p.startsWith("/api/check/")) {
      const id = safeDecode(p.slice("/api/check/".length));
      if (id === null) return json(res, 400, { error: "malformed id" });
      const c = CHECKS.get(id);
      if (!c) return json(res, 404, { error: "unknown check" });
      if (!applies(c)) return json(res, 200, { id: c.id, status: "skip", code: 0, ms: 0,
        detail: "not applicable on " + PLATFORM, output: "", remedy: c.altNote || null });
      const r = await run(c);
      // An optional check that fails means "not installed", which is the
      // expected state until a scenario needs it. Red would be a lie.
      if (c.optional && r.status === "fail") r.status = "absent";
      return json(res, 200, { id: c.id, status: r.status, detail: r.detail,
        code: r.code, ms: r.ms, output: r.output.slice(-8000),
        remedy: r.status === "pass" ? null : c.remedy });
    }

    // POST /api/action/<id>  -> streamed job
    if (write && p.startsWith("/api/action/")) {
      const aid = safeDecode(p.slice("/api/action/".length));
      if (aid === null) return json(res, 400, { error: "malformed id" });
      const a = ACTIONS.get(aid);
      if (!a) return json(res, 404, { error: "unknown action" });
      if (!applies(a)) return json(res, 400, { error: "not applicable on " + PLATFORM });
      return json(res, 200, { job: startJob(a).id });
    }

    // POST /api/scaffold/<id>
    if (write && p.startsWith("/api/scaffold/")) {
      const id = safeDecode(p.slice("/api/scaffold/".length));
      if (id === null || !/^[a-z0-9-]+$/.test(id)) return json(res, 400, { error: "bad id" });
      const src = path.join(SCAFFOLD_DIR, id);
      if (!fs.existsSync(src)) return json(res, 404, { error: "no such scaffold" });
      const dst = path.join(ROOT, "workspace", id);
      copyTree(src, dst);
      imageChecked = null;                 // a build may follow; re-probe next time
      return json(res, 200, { installed: true,
        path: path.relative(ROOT, dst).split(path.sep).join("/"),
        files: fs.readdirSync(dst) });
    }

    // POST /api/run/<scaffold>/<runId>
    if (write && p.startsWith("/api/run/")) {
      const [, , , sid, rid] = p.split("/");
      if (!/^[a-z0-9-]+$/.test(sid || "") || !/^[a-z0-9-]+$/.test(rid || ""))
        return json(res, 400, { error: "bad id" });
      const meta = listScaffolds().find(s => s.id === sid);
      if (!meta) return json(res, 404, { error: "no such scaffold" });
      const entry = (meta.runs || []).find(r => r.id === rid);
      if (!entry) return json(res, 404, { error: "run not declared in lab.scaffold.json" });
      const dir = path.join(ROOT, "workspace", sid);
      if (!fs.existsSync(dir)) return json(res, 409, { error: "scaffold not installed yet" });
      // Paths in a manifest are relative to the workspace. Container runs get
      // that free from `-w /workspace`; host runs have to be told, or they
      // resolve against the lab root and every path is wrong.
      const job = startJob({
        id: sid + ":" + rid, name: meta.name + " — " + entry.name,
        container: entry.container !== false,
        argv: entry.argv,
        timeout: entry.timeout || 3600000
      }, path.join(ROOT, "workspace"));
      // Anything that runs `docker build` may have just created the image. A
      // cached "missing" from before the build would keep reporting it absent
      // for the rest of the session - the exact loop this preflight exists to
      // prevent, pointed the wrong way.
      if (entry.argv[0] === "docker" && entry.argv.includes("build")) imageChecked = null;
      return json(res, 200, { job: job.id });
    }

    // POST /api/job/<id>/cancel
    if (write && p.startsWith("/api/job/") && p.endsWith("/cancel")) {
      const job = jobs.get(p.split("/")[3]);
      if (!job) return json(res, 404, { error: "no such job" });
      return json(res, 200, { cancelled: job.cancel ? job.cancel() : false });
    }

    // GET /api/job/<id>/stream  (SSE)
    if (p.startsWith("/api/job/") && p.endsWith("/stream")) {
      const job = jobs.get(p.split("/")[3]);
      if (!job) return json(res, 404, { error: "no such job" });
      res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-store",
        "Connection": "keep-alive", "X-Accel-Buffering": "no" });
      const send = ev => { try { res.write("data: " + JSON.stringify(ev) + "\n\n"); } catch (_) {} };
      job.lines.forEach(line => send({ line }));
      if (job.done) { send({ done: true, status: job.result.status, code: job.result.code, ms: job.result.ms }); return res.end(); }
      const fn = ev => { send(ev); if (ev.done) { job.listeners.delete(fn); res.end(); } };
      job.listeners.add(fn);
      const ka = setInterval(() => { try { res.write(": ka\n\n"); } catch (_) {} }, 15000);
      req.on("close", () => { job.listeners.delete(fn); clearInterval(ka); });
      return;
    }

    if (p === "/" ) return serveStatic(res, "homelab.html");
    if (req.method === "GET") {
      const rel = safeDecode(p.replace(/^\/+/, ""));
      if (rel === null) return json(res, 400, { error: "malformed path" });
      return serveStatic(res, rel);
    }
    return json(res, 404, { error: "no route" });
  } catch (e) {
    return json(res, 500, { error: String(e && e.message || e) });
  }
});

server.on("error", err => {
  if (err.code === "EADDRINUSE" || err.code === "EACCES") {
    console.error("\n  Cannot bind " + HOST + ":" + PORT + " (" + err.code + ").");
    console.error("  Something is already listening there, or the port is reserved.");
    console.error("  Try a different one:  --port 39500\n");
    process.exit(1);
  }
  throw err;
});

server.listen(PORT, HOST, () => {
  const url = "http://" + HOST + ":" + PORT + "/";
  console.log("");
  console.log("  Home lab control plane  ·  node " + process.version);
  console.log("  " + url);
  console.log("  serving " + ROOT);
  console.log("  " + CONFIG.checks.filter(applies).length + " checks, " + ACTIONS.size + " actions, " + listScaffolds().length + " scaffolds");
  console.log("  loopback only — token injected into the page, not printed here");
  console.log("");
});
function shutdown() {
  for (const job of jobs.values()) if (job.child && !job.done) killTree(job.child, "SIGTERM");
  console.log("\n  stopped");
  process.exit(0);
}
process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
