"""Staying current: a once-a-day notice when a newer EvalSuite is on PyPI, and a one-command upgrade.

Module notes and examples: docs/modules.md#evalsuite_update.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from pathlib import Path

# Kept light: this module runs on every ``import evalsuite`` (the daily notice), so json, pathlib and
# dataclasses are imported only where needed.

PACKAGE = "evalsuite-python"
PYPI_URL = f"https://pypi.org/pypi/{PACKAGE}/json"
DAY = 24 * 3600


class UpdateInfo:
    """Installed and latest released versions (immutable)."""

    __slots__ = ("installed", "latest")
    installed: str
    latest: Optional[str]

    def __init__(self, installed: str, latest: Optional[str]) -> None:
        object.__setattr__(self, "installed", installed)
        object.__setattr__(self, "latest", latest)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"UpdateInfo is immutable; cannot set {name!r}.")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UpdateInfo):
            return NotImplemented
        return (self.installed, self.latest) == (other.installed, other.latest)

    def __hash__(self) -> int:
        return hash((self.installed, self.latest))

    @property
    def update_available(self) -> bool:
        return self.latest is not None and _key(self.latest) > _key(self.installed)

    def __repr__(self) -> str:
        if self.latest is None:
            return f"UpdateInfo(installed={self.installed}, latest=unknown)"
        state = "update available" if self.update_available else "up to date"
        return f"UpdateInfo(installed={self.installed}, latest={self.latest}, {state})"


def _key(version: str) -> tuple[int, ...]:
    """Release tuple of a version string ('1.1.2' -> (1, 1, 2)); pre-release suffixes sort below the release."""
    parts: list[int] = []
    for piece in version.split("."):
        digits = ""
        for ch in piece:
            if not ch.isdigit():
                break
            digits += ch
        parts.append(int(digits) if digits else 0)
        if len(digits) < len(piece):  # e.g. "2rc1": a pre-release of 2
            parts[-1] -= 1
            break
    return tuple(parts)


def _installed() -> str:
    from .version import __version__

    return __version__


def _cache_dir_str() -> str:
    """EvalSuite's cache folder as a string (documented in :mod:`evalsuite.cache`)."""
    env = os.environ.get("EVALSUITE_CACHE")
    if env:
        return os.path.expanduser(env)
    if os.environ.get("XDG_CACHE_HOME"):
        return os.path.join(os.environ["XDG_CACHE_HOME"], "evalsuite")
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return os.path.join(os.environ["LOCALAPPDATA"], "evalsuite")
    return os.path.join(os.path.expanduser("~"), ".cache", "evalsuite")


def _cache_root() -> Path:
    """EvalSuite's cache folder (documented in :mod:`evalsuite.cache`)."""
    from pathlib import Path

    return Path(_cache_dir_str())


def _cache_file() -> str:
    return os.path.join(_cache_dir_str(), "update-check.json")


def _read_cache() -> dict[str, Any]:
    if not os.path.isfile(_cache_file()):
        return {}
    import json

    try:
        with open(_cache_file(), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_cache(data: dict[str, Any]) -> None:
    import json

    try:
        from .cache import cache_dir

        cache_dir(create=True)
        with open(_cache_file(), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data))
    except OSError:
        pass


def _fetch_latest(timeout: float = 3.0) -> Optional[str]:
    """Latest version on PyPI, or None when PyPI cannot be reached."""
    import json
    from urllib.request import Request, urlopen

    try:
        req = Request(PYPI_URL, headers={"Accept": "application/json", "User-Agent": f"evalsuite/{_installed()}"})
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310  # nosec B310 - fixed https URL
            version = json.load(resp)["info"]["version"]
        return str(version)
    except Exception:  # offline, proxy, firewall, malformed response: never an error for the user
        return None


def check_for_update(*, timeout: float = 3.0) -> UpdateInfo:
    """Ask PyPI for the latest release now (refreshes the daily cache)."""
    latest = _fetch_latest(timeout)
    if latest is not None:
        data = _read_cache()
        data.update({"checked": time.time(), "latest": latest})
        _write_cache(data)
    return UpdateInfo(_installed(), latest)


def upgrade(*, quiet: bool = False) -> int:
    """Install the latest release into this Python environment (``python -m pip install --upgrade``).

    Returns pip's exit code. In a virtual environment, conda environment or user install, the upgrade goes
    exactly where the running ``evalsuite`` came from, because it uses this interpreter's pip."""
    import subprocess  # only when upgrading, so importing EvalSuite stays light

    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", PACKAGE]
    if quiet:
        cmd.append("--quiet")
    return subprocess.call(cmd)  # noqa: S603 - fixed arguments


def _disabled() -> bool:
    env = os.environ
    return bool(
        env.get("EVALSUITE_NO_UPDATE_CHECK")
        or env.get("CI")
        or env.get("PYTEST_CURRENT_TEST")
        or "pytest" in sys.modules
    )


def _background_refresh() -> None:
    latest = _fetch_latest()
    if latest is not None:
        data = _read_cache()
        data.update({"checked": time.time(), "latest": latest})
        _write_cache(data)


def _clean_in_background() -> None:
    """Start the automatic cache clearing (evalsuite.cache) in a background thread when it is due (daily), and
    once after every upgrade or downgrade: :func:`after_version_change`."""
    try:
        root = _cache_dir_str()
        stamp = os.path.join(root, ".last-clean")
        if not os.path.isfile(os.path.join(root, ".evalsuite-cache")):
            return
        changed = _version_changed(root)
        if not changed and os.path.exists(stamp) and time.time() - os.stat(stamp).st_mtime < DAY:
            return
    except OSError:
        return

    def run() -> None:
        from .cache import auto_clean

        if changed:
            after_version_change(root)
        auto_clean(force=changed)

    threading.Thread(target=run, name="evalsuite-cache-clean", daemon=True).start()


def _version_changed(root: str) -> bool:
    """Whether the cache was last used by another EvalSuite version (its ``.version`` file)."""
    try:
        with open(os.path.join(root, ".version"), encoding="utf-8") as fh:
            return fh.read().strip() != _installed()
    except OSError:
        return True


def after_version_change(root: Optional[str] = None) -> list[str]:
    """Housekeeping once after an upgrade (or downgrade), run in the background on the first import: drop the
    previous version's update notice and any of its leftovers in EvalSuite's own cache folder (the ``.trash-*``
    folders of an interrupted clearing, files named ``*.v<old version>.*``), record the version, and warn once
    when a second copy of EvalSuite is installed in this environment. Data sets and cached model answers are
    version-independent and stay (the usual age and size limits still apply). Never raises; returns what it
    removed. Off with ``EVALSUITE_CACHE_AUTO_CLEAN=0``."""
    removed: list[str] = []
    try:
        if os.environ.get("EVALSUITE_CACHE_AUTO_CLEAN", "1").strip().lower() in ("0", "false", "no", "off"):
            return removed
        root = root or _cache_dir_str()
        if not os.path.isfile(os.path.join(root, ".evalsuite-cache")):
            return removed  # not a folder EvalSuite created: touch nothing
        import re
        import shutil

        current = _installed()
        own = re.compile(r".*\.v(\d+\.\d+\.\d+[^.]*)\..+")
        for name in os.listdir(root):
            path = os.path.join(root, name)
            m = own.fullmatch(name)
            if name.startswith(".trash-") or (m and m.group(1) != current):
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.remove(path)
                removed.append(name)
        data = _read_cache()
        latest = data.get("latest")
        if isinstance(latest, str) and _key(latest) <= _key(current):  # the notice of a release now installed
            data.pop("latest", None)
            data.pop("notified", None)
            _write_cache(data)
        with open(os.path.join(root, ".version"), "w", encoding="utf-8") as fh:
            fh.write(current)
        dupes = _other_installs()
        if dupes:
            print(
                f"EvalSuite {current} is imported, but other copies are installed too ({'; '.join(dupes)}). "
                f"Remove the extra one with: pip uninstall {PACKAGE} (repeat until only one is left), then "
                f"pip install {PACKAGE}.",
                file=sys.stderr,
            )
    except Exception:  # housekeeping must never break an import
        return removed
    return removed


def _other_installs() -> list[str]:
    """Other installed copies of EvalSuite (metadata of ``evalsuite-python`` found more than once on sys.path,
    e.g. an old editable install next to a regular one)."""
    from importlib.metadata import distributions

    seen = []
    for dist in distributions():
        name = str(dist.metadata["Name"] or "").lower().replace("_", "-")
        if name == PACKAGE:
            seen.append(f"{dist.version} at {getattr(dist, '_path', '?')}")
    return seen[1:] if len(seen) > 1 else []


def notify_on_import() -> None:
    """Print the cached notice (at most once a day) and refresh the cache in the background when stale; also
    start the daily automatic cache clearing when due."""
    _clean_in_background()
    if _disabled():
        return
    data = _read_cache()
    now = time.time()
    latest = data.get("latest")
    installed = _installed()
    if isinstance(latest, str) and _key(latest) > _key(installed) and now - float(data.get("notified", 0)) > DAY:
        print(
            f"EvalSuite {latest} is available (you have {installed}). Upgrade with: evalsuite upgrade "
            f"(or pip install -U {PACKAGE}). Silence with EVALSUITE_NO_UPDATE_CHECK=1.",
            file=sys.stderr,
        )
        data["notified"] = now
        _write_cache(data)
    if now - float(data.get("checked", 0)) > DAY:
        threading.Thread(target=_background_refresh, name="evalsuite-update-check", daemon=True).start()


__all__ = ["UpdateInfo", "check_for_update", "upgrade"]
