#!/usr/bin/env python3
"""Cross-platform launcher for nexusflow_gpu_nexstream_demo with --config YAML support.

Automatically locates the built `nexusflow_gpu_nexstream_demo` executable and
prepends runtime shared library paths (FFmpeg, SDL3, TensorRT, NexStream) on
Windows / Linux / macOS before forwarding `--config <file.yaml>` and any extra
CLI overrides.

Examples:
  python scripts/run_nexstream_demo.py --config examples/nexstream_pipeline/configs/32ch_1080p.yaml
  python scripts/run_nexstream_demo.py --config examples/nexstream_pipeline/configs/64ch_720p.yaml --headless --duration 15
  python scripts/run_nexstream_demo.py --config examples/nexstream_pipeline/configs/16ch_1080p.yaml --output-mode raw --duration 10
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent


def find_executable(explicit_exe: Optional[str], build_dir: str) -> Path:
    if explicit_exe:
        p = Path(explicit_exe)
        if not p.is_absolute():
            p = REPO_ROOT / p
        return p

    is_win = platform.system() == "Windows"
    exe_name = "nexusflow_gpu_nexstream_demo.exe" if is_win else "nexusflow_gpu_nexstream_demo"
    bdir = Path(build_dir)
    if not bdir.is_absolute():
        bdir = REPO_ROOT / bdir

    candidates = [
        bdir / "examples" / "Release" / exe_name,
        bdir / "examples" / exe_name,
        bdir / "examples" / "RelWithDebInfo" / exe_name,
        bdir / "examples" / "Debug" / exe_name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def collect_runtime_lib_dirs() -> List[Path]:
    dirs: List[Path] = []
    seen = set()

    def add_if_exists(p: Path) -> None:
        try:
            rp = p.resolve()
        except OSError:
            return
        if rp.is_dir() and str(rp) not in seen:
            seen.add(str(rp))
            dirs.append(rp)

    is_win = platform.system() == "Windows"

    # TensorRT (env override first, then repo third_party/TensorRT-*)
    trt_env = os.environ.get("TENSORRT_ROOT")
    if trt_env:
        add_if_exists(Path(trt_env) / ("bin" if is_win else "lib"))
        add_if_exists(Path(trt_env) / "lib64")
    for trt_dir in sorted((REPO_ROOT / "third_party").glob("TensorRT-*"), reverse=True):
        add_if_exists(trt_dir / ("bin" if is_win else "lib"))
        add_if_exists(trt_dir / "lib64")

    # NexStream
    ns_env = os.environ.get("NEXSTREAM_ROOT")
    if ns_env:
        add_if_exists(Path(ns_env) / ("bin" if is_win else "lib"))
    if is_win:
        for ns_dir in sorted(Path("C:/Tools").glob("NexStream-*"), reverse=True):
            add_if_exists(ns_dir / "bin")
            add_if_exists(ns_dir / "lib")

    # FFmpeg
    ff_env = os.environ.get("FFMPEG_ROOT")
    if ff_env:
        add_if_exists(Path(ff_env) / ("bin" if is_win else "lib"))
    if is_win:
        add_if_exists(Path("C:/Tools/ffmpeg/bin"))

    # SDL3
    sdl_env = os.environ.get("SDL3_ROOT")
    if sdl_env:
        add_if_exists(Path(sdl_env) / ("lib/x64" if is_win else "lib"))
        add_if_exists(Path(sdl_env) / "bin")
    if is_win:
        add_if_exists(Path("C:/Library/SDL3/lib/x64"))
        add_if_exists(Path("C:/Library/SDL3/bin"))

    return dirs


def build_runtime_env(extra_lib_dirs: List[Path]) -> dict:
    env = os.environ.copy()
    if not extra_lib_dirs:
        return env
    sys_name = platform.system()
    if sys_name == "Windows":
        var = "PATH"
        sep = ";"
    elif sys_name == "Darwin":
        var = "DYLD_LIBRARY_PATH"
        sep = ":"
    else:
        var = "LD_LIBRARY_PATH"
        sep = ":"
    prefix = sep.join(str(d) for d in extra_lib_dirs)
    existing = env.get(var, "")
    env[var] = f"{prefix}{sep}{existing}" if existing else prefix
    return env


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch nexusflow_gpu_nexstream_demo with YAML config and auto runtime library paths.",
        add_help=True,
    )
    parser.add_argument("--config", help="Path to YAML demo config file (forwarded to demo --config).")
    parser.add_argument("--build-dir", default="build", help="CMake build directory (default: build).")
    parser.add_argument("--exe", default=None, help="Explicit path to nexusflow_gpu_nexstream_demo binary.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved command and environment without running.")
    args, extra_args = parser.parse_known_args()

    exe = find_executable(args.exe, args.build_dir)
    if not exe.is_file():
        print(f"Error: executable not found at '{exe}'. Build with -DNF_GPU_ENABLE_CUDA=ON -DNF_GPU_ENABLE_TENSORRT=ON.", file=sys.stderr)
        return 1

    cmd = [str(exe)]
    if args.config:
        cfg_path = Path(args.config)
        if not cfg_path.is_file() and (REPO_ROOT / cfg_path).is_file():
            cfg_path = REPO_ROOT / cfg_path
        if not cfg_path.is_file():
            print(f"Error: YAML config file not found: '{args.config}'", file=sys.stderr)
            return 1
        cmd.extend(["--config", str(cfg_path)])
    cmd.extend(extra_args)

    lib_dirs = collect_runtime_lib_dirs()
    env = build_runtime_env(lib_dirs)

    if args.dry_run:
        print("Executable:", exe)
        print("Runtime lib dirs:", [str(d) for d in lib_dirs])
        print("Command:", " ".join(cmd))
        return 0

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
