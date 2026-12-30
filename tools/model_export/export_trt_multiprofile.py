#!/usr/bin/env python3
"""Build a multi-profile dynamic TensorRT .engine from an ONNX model via trtexec.

TensorRT dynamic-shape engines require one unique optimization profile per
concurrent IExecutionContext (numContexts <= nbProfiles). This tool builds an
engine with N optimization profiles (--profile=0 .. --profile=N-1) using local
trtexec (TensorRT 10+).

Examples:
  # Build a 2-profile engine for tiny_dynamic.onnx (input: Bx3x4x4, B in 1..4)
  python tools/model_export/export_trt_multiprofile.py ^
      --onnx third_party/tiny_dynamic.onnx ^
      --engine third_party/tiny_dynamic_2profiles.engine ^
      --num-profiles 2 ^
      --input-name input ^
      --min-shape 1x3x4x4 --opt-shape 2x3x4x4 --max-shape 4x3x4x4

  # Build a 2-profile FP16 YOLOv8 engine
  python tools/model_export/export_trt_multiprofile.py ^
      --onnx third_party/yolov8n_dynamic.onnx ^
      --engine third_party/yolov8n_2profiles.engine ^
      --num-profiles 2 --fp16 ^
      --input-name images ^
      --min-shape 1x3x640x640 --opt-shape 4x3x640x640 --max-shape 8x3x640x640
"""

import argparse
import glob
import os
import subprocess
import sys
from typing import List


def find_trtexec(explicit: str) -> str:
    if explicit:
        return explicit
    candidates = glob.glob(os.path.join("third_party", "TensorRT-*", "bin", "trtexec.exe"))
    candidates += glob.glob(os.path.join("third_party", "TensorRT-*", "bin", "trtexec"))
    if candidates:
        return sorted(candidates)[-1]
    return "trtexec"


def format_shape_spec(shape: str, input_name: str) -> str:
    if ":" in shape:
        return shape
    return f"{input_name}:{shape}"


def resolve_per_profile(values: List[str], num_profiles: int, flag_name: str) -> List[str]:
    if len(values) == 1:
        return values * num_profiles
    if len(values) == num_profiles:
        return values
    raise ValueError(
        f"{flag_name} must be specified either once (shared across all profiles) "
        f"or {num_profiles} times (got {len(values)})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a multi-profile dynamic TensorRT engine via trtexec"
    )
    parser.add_argument("--onnx", required=True, help="Input dynamic ONNX model path")
    parser.add_argument("--engine", required=True, help="Output TensorRT .engine path")
    parser.add_argument(
        "--trtexec",
        default="",
        help="Path to trtexec binary (auto-detected under third_party/TensorRT-*/bin/)",
    )
    parser.add_argument(
        "--num-profiles",
        type=int,
        default=2,
        help="Number of optimization profiles to create (default: 2)",
    )
    parser.add_argument(
        "--input-name",
        default="input",
        help="Default input tensor name when shape specs omit '<name>:' (default: input)",
    )
    parser.add_argument(
        "--min-shape",
        action="append",
        required=True,
        help="Minimum shape (e.g. 1x3x4x4 or input:1x3x4x4). Repeat per profile or specify once.",
    )
    parser.add_argument(
        "--opt-shape",
        action="append",
        required=True,
        help="Optimal shape (e.g. 2x3x4x4 or input:2x3x4x4). Repeat per profile or specify once.",
    )
    parser.add_argument(
        "--max-shape",
        action="append",
        required=True,
        help="Maximum shape (e.g. 4x3x4x4 or input:4x3x4x4). Repeat per profile or specify once.",
    )
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 precision")
    parser.add_argument(
        "--builder-opt-level",
        type=int,
        default=3,
        help="TensorRT builderOptimizationLevel (default: 3)",
    )
    parser.add_argument(
        "--run-inference",
        action="store_true",
        help="Run trtexec benchmark inference after building (skipped by default)",
    )
    args = parser.parse_args()

    if args.num_profiles < 1:
        print("ERROR: --num-profiles must be >= 1", file=sys.stderr)
        return 1
    if not os.path.exists(args.onnx):
        print(f"ERROR: ONNX file not found: {args.onnx}", file=sys.stderr)
        return 1

    try:
        min_shapes = resolve_per_profile(args.min_shape, args.num_profiles, "--min-shape")
        opt_shapes = resolve_per_profile(args.opt_shape, args.num_profiles, "--opt-shape")
        max_shapes = resolve_per_profile(args.max_shape, args.num_profiles, "--max-shape")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    trtexec = find_trtexec(args.trtexec)
    cmd = [
        trtexec,
        f"--onnx={args.onnx}",
        f"--saveEngine={args.engine}",
        f"--builderOptimizationLevel={args.builder_opt_level}",
    ]
    for profile_idx in range(args.num_profiles):
        min_spec = format_shape_spec(min_shapes[profile_idx], args.input_name)
        opt_spec = format_shape_spec(opt_shapes[profile_idx], args.input_name)
        max_spec = format_shape_spec(max_shapes[profile_idx], args.input_name)
        cmd += [
            f"--profile={profile_idx}",
            f"--minShapes={min_spec}",
            f"--optShapes={opt_spec}",
            f"--maxShapes={max_spec}",
        ]
    if args.fp16:
        cmd.append("--fp16")
    if not args.run_inference:
        cmd.append("--skipInference")

    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
