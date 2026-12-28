#!/usr/bin/env python3
"""Run clang-format over every C/C++/CUDA source file in this repository.

Files are discovered from `git ls-files`, so only project sources are touched:
the read-only `NexusFlow/` submodule, `third_party/`, build directories and
other ignored artifacts are never formatted.  The root `.clang-format` file is
used as the style (no fallback style).

Examples:
  python scripts/clang_format.py
  python scripts/clang_format.py --check

`--check` does not modify files; it prints every non-compliant file and exits
with a non-zero status, which makes it suitable for CI.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent

SOURCE_SUFFIXES = {
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".inl",
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".cu",
    ".cuh",
}
# Top-level directories that must never be formatted.
EXCLUDED_TOP_LEVEL_DIRS = {"NexusFlow", "third_party"}

# Keep each clang-format invocation well below the Windows command-line limit.
MAX_BATCH_CHARS = 8000

VIOLATION_RE = re.compile(r"^(.*?):\d+:\d+: (?:error|warning):")


def find_clang_format(explicit: Optional[str]) -> str:
    candidate = explicit or os.environ.get("CLANG_FORMAT")
    if candidate:
        source = "--clang-format" if explicit else "CLANG_FORMAT"
        resolved = shutil.which(candidate) or candidate
        path = Path(resolved).resolve()
        if path.is_file():
            return str(path)
        raise SystemExit(f"error: clang-format not found at '{candidate}' (from {source})")
    found = shutil.which("clang-format")
    if found:
        return found
    raise SystemExit(
        "error: clang-format not found; install LLVM/clang-format, add it to "
        "PATH, or pass --clang-format / set CLANG_FORMAT"
    )


def list_source_files() -> List[str]:
    try:
        output = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"error: git ls-files failed: {exc}")
    files: List[str] = []
    for entry in output.decode("utf-8").split("\0"):
        if not entry:
            continue
        path = PurePosixPath(entry)
        if path.parts[0] in EXCLUDED_TOP_LEVEL_DIRS:
            continue
        if path.suffix.lower() not in SOURCE_SUFFIXES:
            continue
        if not (REPO_ROOT / entry).is_file():
            continue
        files.append(entry)
    return sorted(files)


def make_batches(files: Sequence[str]) -> List[List[str]]:
    batches: List[List[str]] = []
    current: List[str] = []
    size = 0
    for name in files:
        if current and size + len(name) + 1 > MAX_BATCH_CHARS:
            batches.append(current)
            current = []
            size = 0
        current.append(name)
        size += len(name) + 1
    if current:
        batches.append(current)
    return batches


def run_clang_format(binary: str, batch: Sequence[str], check: bool) -> subprocess.CompletedProcess:
    args = [binary, "--style=file", "--fallback-style=none"]
    args.append("--dry-run" if check else "-i")
    if check:
        args.append("--Werror")
    args.extend(batch)
    return subprocess.run(
        args,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run clang-format over all tracked C/C++/CUDA project files."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check formatting; do not modify files. Exits non-zero on violations.",
    )
    parser.add_argument(
        "--clang-format",
        metavar="PATH",
        help="Path to the clang-format executable (defaults to $CLANG_FORMAT or PATH).",
    )
    args = parser.parse_args()

    binary = find_clang_format(args.clang_format)
    files = list_source_files()
    if not files:
        print("No source files found.")
        return 0

    non_compliant: List[str] = []
    failed_batches: List[subprocess.CompletedProcess] = []
    failed_files = 0
    for batch in make_batches(files):
        result = run_clang_format(binary, batch, args.check)
        if result.returncode == 0:
            continue
        if not args.check:
            failed_batches.append(result)
            failed_files += len(batch)
            continue
        output = (result.stdout or "") + (result.stderr or "")
        matched = set()
        for line in output.splitlines():
            match = VIOLATION_RE.match(line)
            if match:
                matched.add(match.group(1))
        if matched:
            non_compliant.extend(sorted(matched))
        else:
            failed_batches.append(result)
            failed_files += len(batch)

    if failed_batches:
        for result in failed_batches:
            sys.stderr.write(result.stderr or "")
            sys.stderr.write(result.stdout or "")
        print(f"clang-format failed for {failed_files} of {len(files)} file(s).")
        return 1

    if args.check:
        non_compliant = sorted(set(non_compliant))
        if non_compliant:
            print(f"{len(non_compliant)} file(s) need clang-format:")
            for name in non_compliant:
                print(f"  {name}")
            return 1
        print(f"All {len(files)} file(s) are clang-format clean.")
        return 0

    print(f"Formatted {len(files)} file(s) with {Path(binary).name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
