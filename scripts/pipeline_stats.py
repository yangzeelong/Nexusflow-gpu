#!/usr/bin/env python3
"""Run and compare NexusFlow-GPU pipeline benchmark statistics.

The script is a thin reproduction helper around the C++ benchmark driver
(nexusflow_gpu_pipeline_benchmark).  It runs one pipeline configuration, reads
the driver's results.csv / metrics.json / pipeline_benchmark.json, writes a
normalized stats.json (recording the driver's parsed actual format, engine
path/size/SHA-256 alongside the requested CLI values), and can compare two or
more stats.json files produced by separate builds.

Examples:
  python scripts/pipeline_stats.py run --engine model.engine --out-dir .tmp/run-a
  python scripts/pipeline_stats.py compare .tmp/run-a/stats.json .tmp/run-b/stats.json

The compare command prints the comparison table and warnings, and exits
non-zero when any run is not passed, has a non-zero exit_code, or when the
compared configuration differs across runs.  Engine identity is compared by
engine_sha256 when available, falling back to the canonical engine path for
older stats.json files; actual format is compared instead of the requested
--format value.  Config keys that are missing from any input file are skipped
with a warning instead of failing the comparison.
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
    "requested_engine",
    "format",
    "requested_format",
    "engine_sha256",
    "engine_size_bytes",
    "engine_max_batch_size",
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
            REPO_ROOT / "build-cpu" / "tools" / "Release" / f"{name}.exe",
        ]
    else:
        candidates = [
            REPO_ROOT / "build" / "tools" / name,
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
    benchmark: Dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
    exe: Path,
) -> Dict[str, Any]:
    duration_ms = parse_float(row.get("duration_ms"))
    frames_in = parse_int(row.get("frames_in"))
    frames_out = parse_int(row.get("frames_out"))
    fps = (frames_out * 1000.0 / duration_ms) if duration_ms > 0.0 else 0.0
    actual_engine = benchmark.get("engine") or args.engine
    # Only the driver's probe result is the actual format; do not promote the
    # requested --format (often "auto") into the observed value.
    actual_format = benchmark.get("format") or ""
    stats: Dict[str, Any] = {
        "mode": row.get("mode") or args.mode or "single",
        "model": row.get("model", args.model),
        "task": row.get("task", args.task),
        "pattern": row.get("pattern", args.pattern),
        "channels": parse_int(row.get("channels"), args.channels),
        "batch": parse_int(row.get("batch"), args.batch),
        "threads": args.threads,
        "warmup_sec": args.warmup_sec,
        "measure_sec": args.measure_sec,
        "engine": actual_engine,
        "requested_engine": args.engine,
        "format": actual_format,
        "requested_format": args.format,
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
    if benchmark.get("engine_sha256"):
        stats["engine_sha256"] = benchmark["engine_sha256"]
    if "engine_size_bytes" in benchmark:
        stats["engine_size_bytes"] = parse_int(benchmark.get("engine_size_bytes"), 0)
    if "engine_max_batch_size" in benchmark:
        stats["engine_max_batch_size"] = parse_int(benchmark.get("engine_max_batch_size"), 0)
    return stats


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
    benchmark = read_json_file(out_dir / "pipeline_benchmark.json")
    stats = build_stats(row, metrics, benchmark, args, out_dir, exe)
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
        "mode",
        "model",
        "task",
        "pattern",
        "channels",
        "batch",
        "threads",
        "warmup_sec",
        "measure_sec",
    ]


def has_value(item: Dict[str, Any], key: str) -> bool:
    value = item.get(key)
    return value is not None and value != ""


def canonical_engine_path(value: Any) -> str:
    return os.path.normcase(os.path.normpath(str(value)))


def compare_config_value(item: Dict[str, Any], key: str) -> Any:
    value = item.get(key)
    # Older stats.json files (before requested_format existed) stored the
    # requested default --format ("auto") in "format". Treat that as unknown
    # so mixing old and new files does not produce a false mismatch.
    if key == "format" and not has_value(item, "requested_format") and value == "auto":
        return None
    return value


def compare_config(entries: List[tuple]) -> bool:
    stats = [item for _, item in entries]
    failed = False

    def check_values(key: str, values: List[str]) -> None:
        nonlocal failed
        if len(set(values)) > 1:
            failed = True
            print(f"warning: config '{key}' differs across runs: {', '.join(values)}", file=sys.stderr)

    for key in compare_config_keys() + ["format"]:
        values_by_entry = [(name, compare_config_value(item, key)) for name, item in entries]
        missing = [name for name, value in values_by_entry if value is None or value == ""]
        if missing:
            print(
                f"warning: skipping config '{key}' (missing in: {', '.join(missing)})",
                file=sys.stderr,
            )
            continue
        check_values(key, [str(value) for _, value in values_by_entry])

    if all(has_value(item, "engine_sha256") for item in stats):
        check_values("engine_sha256", [str(item["engine_sha256"]) for item in stats])
    elif all(has_value(item, "engine") for item in stats):
        if not all(has_value(item, "engine_sha256") for item in stats):
            print(
                "warning: engine_sha256 missing in one or more runs; "
                "comparing canonical engine path instead",
                file=sys.stderr,
            )
        check_values("engine", [canonical_engine_path(item["engine"]) for item in stats])
    else:
        print(
            "warning: skipping config 'engine' (engine_sha256/engine missing in one or more runs)",
            file=sys.stderr,
        )
    return failed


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
        ("mode", "mode"),
        ("status", "status"),
        ("exit_code", "exit_code"),
        ("frames_in", "frames_in"),
        ("frames_out", "frames_out"),
        ("duration_ms", "duration_ms"),
        ("fps", "fps"),
        ("drops", "drops"),
        ("gpu_errors", "gpu_errors"),
        ("format", "format"),
        ("engine_sha256", "engine_sha256"),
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
        if "process_exit_code" in item:
            process_exit = parse_int(item.get("process_exit_code"), 1)
            if process_exit != 0:
                failed = True
                print(
                    f"warning: run '{name}' process_exit_code is {process_exit} (expected 0)",
                    file=sys.stderr,
                )
    if compare_config(entries):
        failed = True
    if failed:
        print("compare: FAILED (non-passed run or config mismatch)", file=sys.stderr)
        return 1
    print("compare: OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run and compare NexusFlow-GPU pipeline benchmark statistics")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one single-stack pipeline benchmark and write stats.json")
    run.add_argument("--exe", help="path to nexusflow_gpu_pipeline_benchmark executable")
    run.add_argument(
        "--mode",
        choices=["single"],
        default="single",
        help="pipeline execution mode (optional; defaults to 'single')",
    )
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
