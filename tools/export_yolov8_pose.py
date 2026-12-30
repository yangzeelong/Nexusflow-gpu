#!/usr/bin/env python3
"""Export a YOLOv8-pose model to ONNX and build a TensorRT .engine with local trtexec.

By default the exported ONNX keeps the static 1x3x640x640 input and produces
the raw YOLOv8-pose head output `[1, 56, 8400]` (4 box + 1 person score + 17x3
keypoints), which is what YoloV8PosePostprocessor (`yolov8_pose`) decodes.  Passing --dynamic
asks Ultralytics for a dynamic ONNX model (it marks batch, height and width
dynamic) and builds a TensorRT profile whose spatial shape is the requested
imgsz and whose batch range is min/opt/max.

Existing output files are never replaced unless --allow-overwrite is explicit.

Examples:
  python tools/export_yolov8_pose.py
  python tools/export_yolov8_pose.py --weights third_party/yolov8n-pose.pt \\
      --onnx third_party/yolov8n-pose.onnx --engine third_party/yolov8n-pose.engine --fp16
  python tools/export_yolov8_pose.py --skip-onnx   # only rebuild the engine
  python tools/export_yolov8_pose.py --dynamic --min-batch 1 --opt-batch 16 \\
      --max-batch 32 --onnx third_party/yolov8n-pose_dynamic.onnx \\
      --engine third_party/yolov8n-pose_dynamic.engine --fp16
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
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


def export_onnx(weights: str, onnx_path: str, imgsz: int, dynamic: bool) -> int:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        print(f"ERROR: ultralytics is required for ONNX export: {exc}", file=sys.stderr)
        return 1

    mode = "dynamic batch" if dynamic else "static batch 1"
    print(f"Exporting ONNX: model={weights} imgsz={imgsz} ({mode})")
    # Ultralytics writes its ONNX next to the weights file. Export from an
    # isolated copy so a dynamic export cannot overwrite an existing static
    # ONNX asset sitting beside the shared .pt weights.
    with tempfile.TemporaryDirectory(prefix="nf_pose_export_") as temp_dir:
        local_weights = os.path.join(temp_dir, os.path.basename(weights))
        shutil.copy2(weights, local_weights)
        model = YOLO(local_weights)
        exported = str(model.export(format="onnx", imgsz=imgsz, batch=1, dynamic=dynamic, simplify=False))
        if not os.path.isfile(exported):
            print(f"ERROR: ultralytics did not produce an ONNX file: {exported}", file=sys.stderr)
            return 1
        os.makedirs(os.path.dirname(onnx_path) or ".", exist_ok=True)
        os.replace(exported, onnx_path)
    print(f"ONNX written: {onnx_path}")
    return 0


def inspect_onnx_input(onnx_path: str):
    """Return (input_name, dims) for the first ONNX graph input, or None without onnx."""
    try:
        import onnx
    except ImportError:
        return None

    model = onnx.load(onnx_path)
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    inputs = [value for value in model.graph.input if value.name not in initializer_names]
    if not inputs:
        raise ValueError("ONNX graph has no inputs")

    value_info = inputs[0]
    dims = []
    for dim in value_info.type.tensor_type.shape.dim:
        if dim.HasField("dim_param") and dim.dim_param:
            dims.append(dim.dim_param)
        elif dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        else:
            dims.append(None)
    return value_info.name, dims


def validate_dynamic_onnx(input_info, imgsz: int) -> bool:
    input_name, dims = input_info
    if len(dims) != 4:
        print(f"ERROR: dynamic ONNX input '{input_name}' must be NCHW rank 4, got {dims}", file=sys.stderr)
        return False
    batch = dims[0]
    if not (isinstance(batch, str) or batch in (None, 0)):
        print(f"ERROR: dynamic ONNX input '{input_name}' has a static batch dimension: {batch}", file=sys.stderr)
        return False
    channels = dims[1]
    if isinstance(channels, int) and channels not in (None, 0, 3):
        print(f"ERROR: dynamic ONNX input '{input_name}' must have 3 channels, got {dims}", file=sys.stderr)
        return False
    for axis, fixed in (("height", dims[2]), ("width", dims[3])):
        if isinstance(fixed, int) and fixed not in (None, 0, imgsz):
            print(f"ERROR: dynamic ONNX input '{input_name}' has fixed {axis}={fixed}, expected {imgsz} or dynamic",
                  file=sys.stderr)
            return False
    return True


def build_engine(onnx_path: str, engine_path: str, trtexec: str, fp16: bool, imgsz: int,
                 dynamic: bool, min_batch: int = 1, opt_batch: int = 16, max_batch: int = 32,
                 input_name: str = "images") -> int:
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
            f"--minShapes={input_name}:{min_batch}x3x{imgsz}x{imgsz}",
            f"--optShapes={input_name}:{opt_batch}x3x{imgsz}x{imgsz}",
            f"--maxShapes={input_name}:{max_batch}x3x{imgsz}x{imgsz}",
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
                        help="Export dynamic-shape ONNX and build a TensorRT batch profile")
    parser.add_argument("--min-batch", type=int, default=1,
                        help="Dynamic TensorRT profile minimum batch size (default: 1)")
    parser.add_argument("--opt-batch", type=int, default=16,
                        help="Dynamic TensorRT profile optimization batch size (default: 16)")
    parser.add_argument("--max-batch", type=int, default=32,
                        help="Dynamic TensorRT profile maximum batch size (default: 32)")
    parser.add_argument("--allow-overwrite", action="store_true",
                        help="Explicitly allow replacing an existing ONNX or engine output")
    args = parser.parse_args()

    if args.imgsz <= 0:
        print(f"ERROR: --imgsz must be positive, got {args.imgsz}", file=sys.stderr)
        return 1
    if args.min_batch < 1 or args.min_batch > args.opt_batch or args.opt_batch > args.max_batch:
        print("ERROR: batch sizes must satisfy 1 <= --min-batch <= --opt-batch <= --max-batch",
              file=sys.stderr)
        return 1

    outputs = []
    if not args.skip_onnx:
        outputs.append(args.onnx)
    if not args.skip_engine:
        outputs.append(args.engine)
    for output in outputs:
        if os.path.exists(output) and not args.allow_overwrite:
            print(f"ERROR: output already exists (pass --allow-overwrite to replace it): {output}",
                  file=sys.stderr)
            return 1

    if not args.skip_onnx:
        code = download_weights(args.weights_url, args.weights)
        if code != 0:
            return code
        code = export_onnx(args.weights, args.onnx, args.imgsz, args.dynamic)
        if code != 0:
            return code

    if not os.path.exists(args.onnx):
        print(f"ERROR: ONNX file not found: {args.onnx}", file=sys.stderr)
        return 1

    if args.skip_engine:
        return 0

    input_name = "images"
    if args.dynamic:
        try:
            input_info = inspect_onnx_input(args.onnx)
        except Exception as exc:  # noqa: BLE001 - report malformed ONNX input verbatim
            print(f"ERROR: failed to inspect ONNX input: {exc}", file=sys.stderr)
            return 1
        if input_info is None:
            print("WARNING: onnx package unavailable; assuming input name 'images' for --dynamic",
                  file=sys.stderr)
        else:
            if not validate_dynamic_onnx(input_info, args.imgsz):
                return 1
            input_name = input_info[0]

    return build_engine(args.onnx, args.engine, find_trtexec(args.trtexec), args.fp16, args.imgsz,
                        args.dynamic, args.min_batch, args.opt_batch, args.max_batch, input_name)


if __name__ == "__main__":
    raise SystemExit(main())
