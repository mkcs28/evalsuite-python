// The WebAssembly build must give the same results as the native engine: node wasm_vs_native.cjs CASES NATIVE
// (CASES: "metric<TAB>json-args" lines from scripts/bridge_diff.py --dump; NATIVE: the native bridge_lines
// output for them). WebAssembly has its own maths library, so values may differ in the last bit; more than
// 1e-12 (relative) fails.
const fs = require("node:fs");
const es = require("../pkg-node/evalsuite.js");

const cases = fs.readFileSync(process.argv[2], "utf8").trimEnd().split("\n");
const native = fs.readFileSync(process.argv[3], "utf8").trimEnd().split("\n");
if (cases.length !== native.length) throw new Error(`${cases.length} cases but ${native.length} native results`);

const num = (v) => (v === "NaN" ? NaN : v === "Infinity" ? Infinity : v === "-Infinity" ? -Infinity : v);
function compare(a, b, path, out) {
  if (typeof a === "object" && a !== null && typeof b === "object" && b !== null) {
    for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) compare(a[k], b[k], `${path}.${k}`, out);
    return;
  }
  const x = num(a), y = num(b);
  if (typeof x === "number" && typeof y === "number") {
    if (Object.is(x, y)) return;
    out.bits += 1;
    const rel = Math.abs(x - y) / Math.max(1, Math.abs(x), Math.abs(y));
    if (!(rel <= 1e-12)) out.bad.push(`${path}: wasm ${x} vs native ${y}`);
  } else if (x !== y) out.bad.push(`${path}: wasm ${JSON.stringify(a)} vs native ${JSON.stringify(b)}`);
}

const out = { bits: 0, bad: [] };
cases.forEach((line, i) => {
  const tab = line.indexOf("\t");
  const metric = line.slice(0, tab);
  let got;
  try {
    got = es.evaluateJson(metric, line.slice(tab + 1));
  } catch (e) {
    got = `ERR ${e.message}`;
  }
  const want = native[i];
  if (got.startsWith("ERR") || want.startsWith("ERR")) {
    if (got.startsWith("ERR") !== want.startsWith("ERR")) out.bad.push(`${metric}#${i}: wasm ${got} vs native ${want}`);
    return;
  }
  compare(JSON.parse(got), JSON.parse(want), `${metric}#${i}`, out);
});
console.log(`${cases.length} cases: ${out.bits} values differ in the last bits, ${out.bad.length} differ more`);
if (out.bad.length) {
  console.log(out.bad.slice(0, 20).join("\n"));
  process.exit(1);
}
