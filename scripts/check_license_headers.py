#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

COMMENT_PREFIXES: dict[str, str] = {
    ".py": "#",
    ".ts": "//",
    ".gs": "//",
    ".sql": "--",
}

REQUIRED_ROOT_FILES: tuple[str, ...] = ("LICENSE", "NOTICE", "CITATION.cff")

COPYRIGHT_RE = re.compile(
    r"^SPDX-FileCopyrightText:\s+2026(?:-\d{4})?\s+Hoàng Triều\s+<https://github\.com/hoangtrieusp>$"
)
LICENSE_LINE = "SPDX-License-Identifier: Apache-2.0"
HEADER_SCAN_LINES = 10


def get_tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return [REPO_ROOT / p for p in result.stdout.split("\0") if p]


def check_file_header(path: Path, prefix: str) -> list[str]:
    try:
        with path.open("r", encoding="utf-8-sig") as fh:
            lines = [fh.readline().rstrip("\r\n") for _ in range(HEADER_SCAN_LINES)]
    except (OSError, UnicodeDecodeError) as exc:
        return [f"{path}: unable to read file as UTF-8 ({exc})"]

    stripped_comments: list[str] = []
    for line in lines:
        if line.startswith(prefix):
            stripped_comments.append(line[len(prefix):].strip())

    errors: list[str] = []
    if not any(COPYRIGHT_RE.match(c) for c in stripped_comments):
        errors.append(f"{path}: missing or invalid SPDX-FileCopyrightText header")
    if LICENSE_LINE not in stripped_comments:
        errors.append(f"{path}: missing '{prefix} {LICENSE_LINE}'")
    return errors


def main() -> int:
    failures: list[str] = []
    for root_file in REQUIRED_ROOT_FILES:
        if not (REPO_ROOT / root_file).is_file():
            failures.append(f"{root_file}: required legal/attribution file is missing")

    checked_count = 0
    for path in get_tracked_files():
        prefix = COMMENT_PREFIXES.get(path.suffix)
        if prefix is None or not path.is_file():
            continue
        checked_count += 1
        failures.extend(check_file_header(path, prefix))

    if failures:
        print("License header verification FAILED:", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(f"License header verification passed ({checked_count} source files checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
