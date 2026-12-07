# Security policy

## Supported versions

Security fixes are released for the latest minor version of `evalsuite-python` (currently 2.1.x).

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub: **Security → Report a vulnerability** on
https://github.com/mkcs28/evalsuite-python (private vulnerability reporting). Do not open a public issue.

Include the affected version, a minimal example and the impact you expect. You will get an acknowledgement
within 7 days and a fix or mitigation plan within 30 days for confirmed issues; credit is given in the
changelog unless you prefer otherwise.

## How the project is protected

- Releases are published with PyPI Trusted Publishing (OpenID Connect); no API tokens are stored.
- Each release must be approved in the protected `pypi` environment, and the tag must match the version.
- Workflows run with read-only permissions by default; only the release steps get write access.
- CI audits runtime dependencies with `pip-audit` and scans the repository for committed credentials.
- The package never unpickles data (`np.load(..., allow_pickle=False)`), never runs shell commands and
  never evaluates user-supplied code. HTML reports escape all text and contain no scripts.
- Workflow actions are pinned to full commit SHAs and kept current by Dependabot.
- Untrusted text is handled defensively: XML with a DTD or entities is rejected before parsing, deeply
  nested JSON/XML/Python source is reported as invalid instead of crashing the interpreter, and the
  built-in PII detectors run in linear time on adversarial input.

## The compiled core

Since 0.6.0 the hot loops run in a Rust extension (`evalsuite._core`, source in `rust/`). Its only `unsafe` code
reads NumPy arrays in place: the Python side passes the data address of an array it has checked to be
C-contiguous with the expected type and keeps referenced for the call, and Rust only reads it. The one exception,
`resampling="native"` bootstrap draws, writes into an int64 array the Python side has just allocated for that
call (alignment and size are checked first). Every kernel is tested against the Python implementation it
replaces. Rust dependencies are limited to PyO3 and rayon, pinned in
`rust/Cargo.lock`, and kept current by Dependabot. Wheels are built in CI from the tagged commit and published
with PyPI Trusted Publishing. To run without native code, set `EVALSUITE_PURE_PYTHON=1`: the core is then never
loaded and the Python implementations give the same results.

## Patterns you supply

`format_compliance` (and any other function that takes a regular expression) compiles the pattern you pass
with Python's `re` module, which backtracks. A pattern such as `(a+)+$` can take exponential time on some
outputs. Only pass patterns you trust, and prefer patterns without nested quantifiers when scoring
untrusted model outputs.

## Threat model

EvalSuite computes metrics on data you give it. It treats these as **untrusted** and is hardened against them:

- **Files and replies from the network.** Benchmark Parquet files and model-API replies are size-limited
  (64 MiB per JSON reply, 4 GiB per download). The Parquet reader checks every length, count and offset
  against the file, stops decompression at the declared page size and rejects anything inconsistent with
  `ParquetError` (CI fuzzes it with 20,000 corrupted files on every change).
- **Redirects.** Only http(s) redirects are followed, never from https down to http, and API keys or
  `HF_TOKEN` are dropped when a redirect leaves the original host. The Hub token is sent only to the Hub.
- **Model outputs.** EvalSuite never executes model-generated code (HumanEval / MBPP completions must be run
  in your own sandbox). XML is parsed only after rejecting DOCTYPE / ENTITY declarations; the text parsers are
  checked against catastrophic regular-expression backtracking.
- **Option values.** Counts, sizes and seeds are checked, so a malformed value cannot run for hours or
  exhaust memory (resample / permutation counts are capped at 10,000,000; at 20,000 per request in
  `evalsuite serve`).
- **The compiled core.** A panic in the Rust code becomes a Python exception instead of stopping the
  interpreter.

API keys come only from environment variables; they are never written to the cache, logs or error messages.
The cache folder (prompts, model answers, downloads) is created readable by your user only.

`evalsuite serve` binds to localhost by default; to expose it, set a token (`--token` or `EVALSUITE_TOKEN`).
Requests are limited to 50 MiB and 20,000 resamples, and internal errors are reported without details.

## Supply chain

Releases are built in GitHub Actions from pinned actions (by commit SHA) and published with trusted
publishing (no stored tokens). Every release file carries signed build provenance
(`gh attestation verify <file> -R mkcs28/evalsuite-python`) and a CycloneDX SBOM. CI runs bandit, zizmor
(workflow security), pip-audit and cargo-audit on every change.

