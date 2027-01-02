#!/usr/bin/env python3
"""Fail when Vale reports an alert on a published page.

The style `HhText` is shared with other packages and lives in a public repository of its own. Each run downloads
the newest commit of it, puts it beside a copy of the styles of `.vale/styles/` in a temporary folder, and runs
Vale with `.vale.ini` pointed there. The repository keeps no copy of the shared rules, and a run that cannot
download them fails without checking a page.

The rules of `.vale/styles/` have warning level, and Vale exits 0 on a warning, so its own exit code cannot gate
a build. This script runs Vale over the tracked pages, prints each alert with its page, line, and rule, and exits
1 when any alert exists.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

PAGES = ("docs", "README.md")

ROOT = Path(__file__).resolve().parent.parent
SHARED_STYLE = "HhText"
SHARED_RULES_URL = "https://github.com/lassiterdc/hh-text-style.git"
DOWNLOAD_TRIES = 3
DOWNLOAD_TIMEOUT_SECONDS = 60


class RulesUnavailable(Exception):
    """The shared rules could not be downloaded."""


def _download_rules(target: Path) -> str:
    """Clone the newest commit of the shared rules into `target` and return its id."""
    # Line ends stay as they are in the commit, and a missing repository must not ask for a password.
    clone = ["git", "-c", "core.autocrlf=false", "clone", "--quiet", "--depth", "1", SHARED_RULES_URL, str(target)]
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    reason = ""
    for _ in range(DOWNLOAD_TRIES):
        shutil.rmtree(target, ignore_errors=True)  # a clone that timed out leaves a partial folder
        try:
            done = subprocess.run(
                clone, capture_output=True, text=True, check=False, env=env, timeout=DOWNLOAD_TIMEOUT_SECONDS
            )
        except subprocess.TimeoutExpired:
            reason = f"no answer within {DOWNLOAD_TIMEOUT_SECONDS} s"
            continue
        if done.returncode == 0:
            break
        reason = done.stderr.strip()
    else:
        raise RulesUnavailable(
            f"the shared rules could not be downloaded from {SHARED_RULES_URL} in {DOWNLOAD_TRIES} tries: {reason}"
        )
    head = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    if head.returncode != 0 or not any((target / SHARED_STYLE).glob("*.yml")):
        raise RuntimeError(f"{SHARED_RULES_URL} holds no rules of the style {SHARED_STYLE}")
    return head.stdout.strip()


@contextmanager
def vale_settings() -> Iterator[Path]:
    """The Vale configuration of this repository with the newest shared rules, in a folder removed on exit.

    Yields the path of a copy of `.vale.ini` whose `StylesPath` is the folder `styles` beside it.
    """
    with tempfile.TemporaryDirectory(prefix="check-vale-") as folder:
        work = Path(folder)
        commit = _download_rules(work / "shared")
        print(f"check_vale.py: shared rules {SHARED_STYLE} at commit {commit}", flush=True)
        styles = work / "styles"
        shutil.copytree(ROOT / ".vale" / "styles", styles)
        shutil.copytree(work / "shared" / SHARED_STYLE, styles / SHARED_STYLE)
        settings = (ROOT / ".vale.ini").read_text(encoding="utf-8")
        config = work / ".vale.ini"
        config.write_text(
            re.sub(r"(?m)^StylesPath\s*=.*$", lambda _: f"StylesPath = {styles.as_posix()}", settings),
            encoding="utf-8",
        )
        yield config


def tracked_pages() -> list[str]:
    """The Markdown pages under `PAGES` that git tracks.

    The documentation build writes generated pages into `docs/` (they are gitignored), so Vale is given the tracked
    files and not the directory.
    """
    listed = subprocess.run(["git", "ls-files", "-z", *PAGES], capture_output=True, text=True, check=True).stdout
    return sorted(path for path in listed.split("\0") if path.endswith(".md"))


def main() -> int:
    vale = shutil.which("vale")
    if vale is None:
        print("check_vale.py: `vale` is not on PATH; run `pip install vale`.", file=sys.stderr)
        return 2
    try:
        with vale_settings() as config:
            run = subprocess.run(
                [vale, f"--config={config}", "--output=JSON", *tracked_pages()],
                capture_output=True,
                text=True,
                check=False,
            )
    except (RulesUnavailable, RuntimeError) as error:
        print(f"check_vale.py: {error}", file=sys.stderr)
        return 1
    if run.returncode not in (0, 1):
        print(run.stderr or run.stdout, file=sys.stderr)
        return 2
    alerts = json.loads(run.stdout or "{}")
    count = 0
    for page, found in sorted(alerts.items()):
        for alert in found:
            count += 1
            print(f"{page}:{alert['Line']}: {alert['Check']}: {alert['Message']}")
    print(f"check_vale.py: {count} alert(s) over {', '.join(PAGES)}")
    return 1 if count else 0


if __name__ == "__main__":
    sys.exit(main())
