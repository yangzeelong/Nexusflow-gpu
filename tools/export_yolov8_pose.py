#!/usr/bin/env python3
"""Export a YOLOv8-pose model to ONNX and build a TensorRT .engine with local trtexec.

The exported ONNX keeps the static 1x3x640x640 input and produces the raw
YOLOv8-pose head output `[1, 56, 8400]` (4 box + 1 person score + 17x3 keypoints),
which is what GpuPosePostprocessModule decodes.

Examples:
  python tools/export_yolov8_pose.py
  python tools/export_yolov8_pose.py --weights third_party/yolov8n-pose.pt \\
      --onnx third_party/yolov8n-pose.onnx --engine third_party/yolov8n-pose.engine --fp16
  python tools/export_yolov8_pose.py --skip-onnx   # only rebuild the engine
"""

import argparse
import glob
import os
import subprocess
import sys
import urllib.request

DEFAULT_WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt"


def find_trtexec(explicit: str) -> str:
    if explicit:
        return explicit
    candidates = glob.glob(os.path.join("third_party", "TensorRT-*", "bin", "trtexec.exe"))
    candidates += glob.glob(os.path.join("third_party", "TensorRT-*", "bin", "trtexec"))
    if candidates:
        return candidates[0]
    return "trtexec"


def download_weights(url: str, dest: str) -> int:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"Reusing existing weights: {dest}")
        return 0
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as exc:  # noqa: BLE001 - report any download failure verbatim
        print(f"ERROR: failed to download weights: {exc}", file=sys.stderr)
        return 1
    return 0


def export_onnx(weights: str, onnx_path: str, imgsz: int) -> int:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        print(f"ERROR: ultralytics is required for ONNX export: {exc}", file=sys.stderr)
        return 1

    print(f"Exporting ONNX: model={weights} imgsz={imgsz} (static batch 1)")
    model = YOLO(weights)
    exported = model.export(format="onnx", imgsz=imgsz, batch=1, dynamic=False, simplify=False)
    exported = str(exported)
    if os.path.abspath(exported) != os.path.abspath(onnx_path):
        os.makedirs(os.path.dirname(onnx_path) or ".", exist_ok=True)
        if os.path.exists(onnx_path):
            os.remove(onnx_path)
        os.replace(exported, onnx_path)
    print(f"ONNX written: {onnx_path}")
    return 0


def build_engine(onnx_path: str, engine_path: str, trtexec: str, fp16: bool, imgsz: int, dynamic: bool) -> int:
    cmd = [
        trtexec,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--builderOptimizationLevel=3",
    ]
    # A static ONNX already fixes its shapes; trtexec rejects explicit shape
    # flags for static models ("Static model does not take explicit shapes").
    if dynamic:
        cmd += [
            f"--minShapes=images:1x3x{imgsz}x{imgsz}",
            f"--optShapes=images:1x3x{imgsz}x{imgsz}",
            f"--maxShapes=images:1x3x{imgsz}x{imgsz}",
        ]
    if fp16:
        cmd.append("--fp16")

    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLOv8-pose to ONNX and build a TensorRT engine")
    parser.add_argument("--weights", default=os.path.join("third_party", "yolov8n-pose.pt"),
                        help="YOLOv8-pose .pt weights (downloaded when missing)")
    parser.add_argument("--weights-url", default=DEFAULT_WEIGHTS_URL, help="Download URL for the weights")
    parser.add_argument("--onnx", default=os.path.join("third_party", "yolov8n-pose.onnx"),
                        help="Output ONNX path")
    parser.add_argument("--engine", default=os.path.join("third_party", "yolov8n-pose.engine"),
                        help="Output TensorRT engine path")
    parser.add_argument("--trtexec", default="", help="Path to trtexec binary (auto-detected under third_party/)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fp16", dest="fp16", action="store_true", default=True, help="Enable FP16 precision (default)")
    parser.add_argument("--no-fp16", dest="fp16", action="store_false", help="Disable FP16 precision")
    parser.add_argument("--skip-onnx", action="store_true", help="Reuse an existing ONNX file")
    parser.add_argument("--skip-engine", action="store_true", help="Only export the ONNX file")
    parser.add_argument("--dynamic", action="store_true",
                        help="Pass explicit batch shapes to trtexec (only for ONNX models with a dynamic batch)")
    args = parser.parse_args()

    if not args.skip_onnx:
        code = download_weights(args.weights_url, args.weights)
        if code != 0:
            return code
        code = export_onnx(args.weights, args.onnx, args.imgsz)
        if code != 0:
            return code

    if not os.path.exists(args.onnx):
        print(f"ERROR: ONNX file not found: {args.onnx}", file=sys.stderr)
        return 1

    if args.skip_engine:
        return 0

    return build_engine(args.onnx, args.engine, find_trtexec(args.trtexec), args.fp16, args.imgsz, args.dynamic)


if __name__ == "__main__":
    raise SystemExit(main())
