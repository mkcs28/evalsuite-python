// Assemble the npm package in ./npm: the Node build as the main entry and the web build under ./web.
const fs = require("node:fs");
const path = require("node:path");
const root = path.join(__dirname, "..");
const out = path.join(root, "npm");
fs.rmSync(out, { recursive: true, force: true });
fs.mkdirSync(path.join(out, "web"), { recursive: true });
for (const f of fs.readdirSync(path.join(root, "pkg-node"))) {
  // The generated loader becomes evalsuite_node.js; evalsuite.js (below) loads it on first use.
  const name = f === "evalsuite.js" ? "evalsuite_node.js" : f;
  if (f.startsWith("evalsuite")) fs.copyFileSync(path.join(root, "pkg-node", f), path.join(out, name));
}
// Lazy entry point: requiring or importing "evalsuite" is instant; the WebAssembly module is read and compiled
// on the first call, once, and shared by every later call. Each export is a plain `exports.name = ...`
// assignment so Node's ESM named imports (`import { evaluate } from "evalsuite"`) keep working.
const engine = require(path.join(root, "pkg-node", "evalsuite.js"));
const lines = [
  '"use strict";',
  "// EvalSuite for Node: the WebAssembly engine (evalsuite_node.js) loads on first use.",
  "let engine;",
  'const load = () => (engine ??= require("./evalsuite_node.js"));',
];
for (const [name, value] of Object.entries(engine)) {
  if (!/^[A-Za-z_$][\w$]*$/.test(name)) continue;
  if (typeof value === "function" && !/^class\b/.test(Function.prototype.toString.call(value))) {
    lines.push(`exports.${name} = function ${name}(...args) { return load().${name}(...args); };`);
  } else {
    lines.push(`Object.defineProperty(exports, ${JSON.stringify(name)}, { enumerable: true, get: () => load().${name} });`);
  }
}
fs.writeFileSync(path.join(out, "evalsuite.js"), lines.join("\n") + "\n");
for (const f of fs.readdirSync(path.join(root, "pkg-web"))) {
  if (f.startsWith("evalsuite")) fs.copyFileSync(path.join(root, "pkg-web", f), path.join(out, "web", f));
}
// wasm-pack puts inline JavaScript (#[wasm_bindgen(inline_js = ...)]) in snippets/, imported by the loaders.
for (const [from, to] of [["pkg-node", "."], ["pkg-web", "web"]]) {
  const dir = path.join(root, from, "snippets");
  if (fs.existsSync(dir)) fs.cpSync(dir, path.join(out, to, "snippets"), { recursive: true });
}
const cargo = fs.readFileSync(path.join(root, "..", "Cargo.toml"), "utf8");
const version = /^version = "(.+)"/m.exec(cargo)[1];
const pkg = {
  name: "evalsuite",
  version,
  description: "Evaluation metrics (classification, regression, text, drift) from the EvalSuite Rust engine, for Node and the browser via WebAssembly.",
  license: "MIT OR Apache-2.0",
  author: "Manoj Kumar C S <cs.manojkumar18@gmail.com>",
  repository: { type: "git", url: "https://github.com/mkcs28/evalsuite-python" },
  homepage: "https://github.com/mkcs28/evalsuite-python",
  keywords: ["metrics", "evaluation", "machine-learning", "wasm", "bleu", "f1", "roc-auc"],
  main: "evalsuite.js",
  types: "evalsuite.d.ts",
  exports: {
    ".": { types: "./evalsuite.d.ts", browser: "./web/evalsuite.js", default: "./evalsuite.js" },
    "./web": "./web/evalsuite.js",
  },
  files: ["evalsuite*", "snippets/", "web/", "README.md"],
  engines: { node: ">=26" },
};
fs.writeFileSync(path.join(out, "package.json"), JSON.stringify(pkg, null, 2) + "\n");
fs.copyFileSync(path.join(root, "README.md"), path.join(out, "README.md"));
console.log("npm package", version, "in", out);
