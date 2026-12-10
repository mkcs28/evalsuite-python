//! Reads `metric<TAB>json-args` lines on stdin and prints each result (or `ERR <message>`) on one line: the
//! engine behind the npm, C and Julia packages, for `scripts/bridge_diff.py` to compare with Python.
use std::io::{BufRead, Write};

fn main() {
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for line in stdin.lock().lines() {
        let line = line.expect("stdin");
        let (metric, args) = line.split_once('\t').unwrap_or((line.as_str(), "{}"));
        match evalsuite::bridge::call(metric, args) {
            Ok(r) => writeln!(out, "{r}"),
            Err(e) => writeln!(out, "ERR {e}"),
        }
        .expect("stdout");
    }
}
