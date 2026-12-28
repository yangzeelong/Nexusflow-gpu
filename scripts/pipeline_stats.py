#!/usr/bin/env python3
"""Run and compare NexusFlow-GPU pipeline benchmark statistics.

The script is a thin reproduction helper around the C++ benchmark driver
(nexusflow_gpu_pipeline_benchmark).  It runs one pipeline configuration, reads
the driver's results.csv / metrics.json, writes a normalized stats.json, and
can compare two or more stats.json files produced by separate builds.

Examples:
  python scripts/pipeline_stats.py run --mode staged --engine model.engine --out-dir .tmp/run-staged
  python scripts/pipeline_stats.py compare .tmp/a/stats.json .tmp/b/stats.json

The compare command prints the comparison table and warnings, and exits
non-zero when any run is not passed, has a non-zero exit_code, or when the
compared configuration (including engine/format) differs across runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parent.parent
RESULT_COLUMNS = [
    "mode",
    "model",
    "task",
    "pattern",
    "channels",
    "batch",
    "exit_code",
    "duration_ms",
    "status",
    "log",
    "frames_in",
    "frames_out",
]
STAT_KEYS = [
    "mode",
    "model",
    "task",
    "pattern",
    "channels",
    "batch",
    "threads",
    "warmup_sec",
    "measure_sec",
    "engine",
    "format",
    "status",
    "exit_code",
    "frames_in",
    "frames_out",
    "duration_ms",
    "fps",
    "drops",
    "gpu_errors",
]


def default_executable() -> Path:
    name = "nexusflow_gpu_pipeline_benchmark"
    if platform.system() == "Windows":
        candidates = [
            REPO_ROOT / "build" / "tools" / "Release" / f"{name}.exe",
        ]
    else:
        candidates = [
            REPO_ROOT / "build" / "tools" / name,
            REPO_ROOT / "build-linux-full" / "tools" / name,
            REPO_ROOT / "build" / "tools" / "Release" / name,
            REPO_ROOT / "build-cuda" / "tools" / name,
        ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def read_results_csv(path: Path) -> Dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"results.csv not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != RESULT_COLUMNS:
            raise ValueError(f"unexpected results.csv header: {reader.fieldnames}")
        rows = list(reader)
    if len(rows) != 1:
        raise ValueError(f"results.csv must contain exactly one data row, got {len(rows)}")
    return rows[0]


def read_json_file(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def parse_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def build_stats(
    row: Dict[str, str],
    metrics: Dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
    exe: Path,
) -> Dict[str, Any]:
    duration_ms = parse_float(row.get("duration_ms"))
    frames_in = parse_int(row.get("frames_in"))
    frames_out = parse_int(row.get("frames_out"))
    fps = (frames_out * 1000.0 / duration_ms) if duration_ms > 0.0 else 0.0
    return {
        "mode": row.get("mode", args.mode),
        "model": row.get("model", args.model),
        "task": row.get("task", args.task),
        "pattern": row.get("pattern", args.pattern),
        "channels": parse_int(row.get("channels"), args.channels),
        "batch": parse_int(row.get("batch"), args.batch),
        "threads": args.threads,
        "warmup_sec": args.warmup_sec,
        "measure_sec": args.measure_sec,
        "engine": args.engine,
        "format": args.format,
        "status": row.get("status", "failed"),
        "exit_code": parse_int(row.get("exit_code"), 1),
        "frames_in": frames_in,
        "frames_out": frames_out,
        "duration_ms": round(duration_ms, 3),
        "fps": round(fps, 3),
        "drops": parse_int(metrics.get("drops"), max(0, frames_in - frames_out)),
        "gpu_errors": parse_int(metrics.get("gpu_errors"), 0),
        "executable": str(exe),
        "out_dir": str(out_dir),
        "raw_log": row.get("log", ""),
    }


def cmd_run(args: argparse.Namespace) -> int:
    exe = Path(args.exe).resolve() if args.exe else default_executable()
    if not exe.is_file():
        return fail(f"benchmark executable not found: {exe} (pass --exe or build first)")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    command = [
        str(exe),
        "--mode",
        args.mode,
        "--model",
        args.model,
        "--task",
        args.task,
        "--engine",
        args.engine,
        "--channels",
        str(args.channels),
        "--batch",
        str(args.batch),
        "--pattern",
        args.pattern,
        "--warmup-sec",
        str(args.warmup_sec),
        "--measure-sec",
        str(args.measure_sec),
        "--threads",
        str(args.threads),
        "--format",
        args.format,
        "--out-dir",
        str(out_dir),
    ]
    if args.onnx:
        command.extend(["--onnx", args.onnx])
    if args.pattern == "burst":
        command.extend(
            ["--burst-busy-ms", str(args.burst_busy_ms), "--burst-idle-ms", str(args.burst_idle_ms)]
        )

    print("run:", " ".join(command))
    started = time.time()
    completed = subprocess.run(
        command,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    wall = time.time() - started
    (out_dir / "stdout.log").write_text(completed.stdout or "", encoding="utf-8")
    (out_dir / "stderr.log").write_text(completed.stderr or "", encoding="utf-8")
    (out_dir / "command.log").write_text(" ".join(command) + "\n", encoding="utf-8")

    try:
        row = read_results_csv(out_dir / "results.csv")
    except (OSError, ValueError) as exc:
        print(completed.stdout or "", end="")
        print(completed.stderr or "", file=sys.stderr, end="")
        return fail(f"benchmark did not produce valid results.csv (exit {completed.returncode}): {exc}")

    metrics = read_json_file(out_dir / "metrics.json")
    stats = build_stats(row, metrics, args, out_dir, exe)
    stats["process_exit_code"] = completed.returncode
    stats["wall_sec"] = round(wall, 3)
    stats_path = out_dir / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        "stats: mode={mode} status={status} exit={exit_code} frames={frames_in}/{frames_out} "
        "duration_ms={duration_ms} fps={fps} drops={drops} gpu_errors={gpu_errors}".format(**stats)
    )
    print(f"saved: {stats_path}")
    return 0 if completed.returncode == 0 and stats["status"] == "passed" else 1


def load_stats(path: Path) -> Dict[str, Any]:
    if path.is_dir():
        path = path / "stats.json"
    if not path.is_file():
        raise FileNotFoundError(f"stats.json not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"invalid stats.json: {path}")
    return data


def compare_config_keys() -> List[str]:
    return [
        "model",
        "task",
        "pattern",
        "channels",
        "batch",
        "threads",
        "warmup_sec",
        "measure_sec",
        "engine",
        "format",
    ]


def cmd_compare(args: argparse.Namespace) -> int:
    try:
        entries = [(str(path), load_stats(Path(path))) for path in args.stats]
    except (OSError, ValueError) as exc:
        return fail(str(exc))
    if len(entries) < 2:
        return fail("compare needs at least two stats.json files")

    names = [name for name, _ in entries]
    stats = [item for _, item in entries]
    rows: List[List[str]] = []
    for label, key in [
        ("status", "status"),
        ("exit_code", "exit_code"),
        ("frames_in", "frames_in"),
        ("frames_out", "frames_out"),
        ("duration_ms", "duration_ms"),
        ("fps", "fps"),
        ("drops", "drops"),
        ("gpu_errors", "gpu_errors"),
    ]:
        values = [str(item.get(key, "")) for item in stats]
        rows.append([label] + values)
    base_fps = parse_float(stats[0].get("fps"))
    delta_row = ["fps_delta_vs_first"]
    for index, item in enumerate(stats):
        fps = parse_float(item.get("fps"))
        if index == 0:
            delta_row.append("0.0%")
        elif base_fps > 0.0:
            delta_row.append(f"{(fps - base_fps) * 100.0 / base_fps:+.1f}%")
        else:
            delta_row.append("n/a")
    rows.append(delta_row)

    first_width = max(len("metric"), max(len(row[0]) for row in rows))
    widths = [first_width] + [
        max(len(names[i]), *(len(row[i + 1]) for row in rows)) for i in range(len(names))
    ]

    def fmt(row: List[str]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))

    print(fmt(["metric"] + names))
    print(fmt(["------"] + ["--------"] * len(names)))
    for row in rows:
        print(fmt(row))

    failed = False
    for name, item in entries:
        status = str(item.get("status", ""))
        if status != "passed":
            failed = True
            print(f"warning: run '{name}' status is '{status}' (expected 'passed')", file=sys.stderr)
        exit_code = parse_int(item.get("exit_code"), 1)
        if exit_code != 0:
            failed = True
            print(f"warning: run '{name}' exit_code is {exit_code} (expected 0)", file=sys.stderr)
    for key in compare_config_keys():
        values = [str(item.get(key, "")) for item in stats]
        if len(set(values)) > 1:
            failed = True
            print(f"warning: config '{key}' differs across runs: {', '.join(values)}", file=sys.stderr)
    if failed:
        print("compare: FAILED (non-passed run or config mismatch)", file=sys.stderr)
        return 1
    print("compare: OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run and compare NexusFlow-GPU pipeline benchmark statistics")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one staged or fused pipeline benchmark and write stats.json")
    run.add_argument("--exe", help="path to nexusflow_gpu_pipeline_benchmark executable")
    run.add_argument("--mode", choices=["staged", "fused"], required=True)
    run.add_argument("--model", default="yolov8n")
    run.add_argument("--task", default="detection")
    run.add_argument("--engine", required=True)
    run.add_argument("--onnx")
    run.add_argument("--channels", type=int, default=16)
    run.add_argument("--batch", type=int, default=16)
    run.add_argument("--pattern", choices=["steady", "burst"], default="steady")
    run.add_argument("--warmup-sec", type=float, default=1.0)
    run.add_argument("--measure-sec", type=float, default=10.0)
    run.add_argument("--threads", type=int, default=0)
    run.add_argument("--format", choices=["auto", "xyxy6", "yolov8"], default="auto")
    run.add_argument("--burst-busy-ms", type=float, default=100.0)
    run.add_argument("--burst-idle-ms", type=float, default=100.0)
    run.add_argument("--out-dir", default=str(REPO_ROOT / ".tmp" / "pipeline-runs"))
    run.set_defaults(func=cmd_run)

    compare = sub.add_parser(
        "compare",
        help="compare two or more stats.json files (non-zero exit on failed run or config mismatch)",
    )
    compare.add_argument("stats", nargs="+", help="stats.json files or result directories")
    compare.set_defaults(func=cmd_compare)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
