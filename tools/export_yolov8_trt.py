#!/usr/bin/env python3
"""Build a YOLOv8 TensorRT .engine from an ONNX model using local trtexec.

Examples:
  python tools/export_yolov8_trt.py --onnx third_party/yolov8n.onnx --engine third_party/yolov8n.engine --fp16
  python tools/export_yolov8_trt.py --onnx third_party/yolov8n_dynamic.onnx --engine third_party/yolov8n.engine \\
      --fp16 --dynamic --min-batch 1 --opt-batch 1 --max-batch 4
"""

import argparse
import glob
import os
import subprocess
import sys


def find_trtexec(explicit: str) -> str:
    if explicit:
        return explicit
    candidates = glob.glob(os.path.join("third_party", "TensorRT-*", "bin", "trtexec.exe"))
    candidates += glob.glob(os.path.join("third_party", "TensorRT-*", "bin", "trtexec"))
    if candidates:
        return candidates[0]
    return "trtexec"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a YOLOv8 TensorRT engine via trtexec")
    parser.add_argument("--onnx", required=True, help="Input YOLOv8 ONNX path (e.g. yolov8n.onnx)")
    parser.add_argument("--engine", required=True, help="Output TensorRT engine path (e.g. yolov8n.engine)")
    parser.add_argument("--trtexec", default="", help="Path to trtexec binary (auto-detected under third_party/)")
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 precision")
    parser.add_argument("--dynamic", action="store_true",
                        help="Apply dynamic batch shapes (only for ONNX models with a dynamic batch dimension)")
    parser.add_argument("--min-batch", type=int, default=1)
    parser.add_argument("--opt-batch", type=int, default=1)
    parser.add_argument("--max-batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    if not os.path.exists(args.onnx):
        print(f"ERROR: ONNX file not found: {args.onnx}", file=sys.stderr)
        return 1

    trtexec = find_trtexec(args.trtexec)
    cmd = [
        trtexec,
        f"--onnx={args.onnx}",
        f"--saveEngine={args.engine}",
        "--builderOptimizationLevel=3",
    ]
    if args.dynamic:
        cmd += [
            f"--minShapes=images:{args.min_batch}x3x{args.imgsz}x{args.imgsz}",
            f"--optShapes=images:{args.opt_batch}x3x{args.imgsz}x{args.imgsz}",
            f"--maxShapes=images:{args.max_batch}x3x{args.imgsz}x{args.imgsz}",
        ]
    if args.fp16:
        cmd.append("--fp16")

    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
