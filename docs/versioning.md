# Version numbers

EvalSuite 3.0.0 starts a new release line. It is fully compatible with 2.x: no function, argument or result
changed. From here, every release follows the same pattern.

| Release | Example | What it contains | Installed by |
| --- | --- | --- | --- |
| Final | `3.1.0` | New features and improvements, after the pre-releases below | `pip install evalsuite-python` |
| Fix | `3.1.1` | Bug fixes only | `pip install evalsuite-python` |
| Alpha | `3.2.0a1`, `3.2.0a2` | Work in progress for the next final release; may still change | `pip install --pre evalsuite-python` |
| Beta | `3.2.0b1` | Feature-complete; testing | `pip install --pre evalsuite-python` |
| Release candidate | `3.2.0rc1` | Expected to become the final release unchanged | `pip install --pre evalsuite-python` |

A plain `pip install` never picks a pre-release, so production installs only get final and fix releases.
To try the next version early, use `pip install --pre evalsuite-python`, or pin one:
`pip install "evalsuite-python==3.2.0rc1"`.

**Stability.** Within the 3.x line, public functions and their arguments are not removed or renamed: a test
(`tests/test_api_lock.py`) compares the whole public API with a reviewed snapshot on every change. When something
has to go, it first warns (`EvalSuiteDeprecationWarning`, naming the replacement) and is removed only in the next
major version; see the [deprecation policy](deprecation.md).
Numbers produced by a metric only change to fix a bug, and every such change is listed in the
[changelog](https://github.com/mkcs28/evalsuite-python/blob/main/CHANGELOG.md).

**Other packages.** The Rust crates, the R, Julia and WebAssembly bindings and the conda recipe share the same
number. Rust writes pre-releases its own way: Python `3.2.0a1` is Rust `3.2.0-alpha.1`, and `3.2.0rc1` is
`3.2.0-rc.1`.

**Releasing (maintainers).** Set the version in `src/evalsuite/version.py` and `rust/Cargo.toml` (and the
crates), then push a tag of the same version: `git tag v3.2.0a1 && git push origin v3.2.0a1`. The release workflow
checks that the two agree, publishes to PyPI and marks pre-releases as such on GitHub.
