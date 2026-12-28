#!/usr/bin/env python3
"""Validate a v0.3.0 model asset manifest used by the A/B benchmark runner."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.model_export.manifest_utils import (  # noqa: E402
    SHAPE_OPTIONS,
    check_asset_files,
    load_manifest,
    parse_trtexec_shapes,
    trtexec_option_values,
)

_PROGRAM_RE = re.compile(r'^\s*(?:"([^"]+)"|\'([^\']+)\'|(\S+))')


def _normalized_path(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def _command_program(command: str) -> Optional[str]:
    match = _PROGRAM_RE.match(command)
    if match is None:
        return None
    return match.group(1) or match.group(2) or match.group(3)


def validate_asset_contracts(
    manifest: Dict[str, Any],
    selected_models: Optional[List[str]] = None,
) -> List[str]:
    """Strict CLI checks: real files, ONNX input metadata, and real trtexec paths.

    ``load_manifest`` remains schema-only for synthetic runner fixtures.  Real
    asset acceptance must use this function or the CLI below.
    """
    errors = check_asset_files(manifest, selected_models)
    try:
        import onnx
    except ImportError:
        return errors + ["onnx package is required to inspect manifest ONNX inputs"]

    for index, model in enumerate(manifest.get("models", [])):
        if selected_models and model.get("name") not in selected_models:
            continue
        prefix = f"models[{index}]"
        name = model.get("name", "<unknown>")
        onnx_path = model.get("onnx", "")
        engine_path = model.get("engine", "")
        command = model.get("trtexecCommand", "")

        program = _command_program(command)
        if not program:
            errors.append(f"{name}: trtexecCommand has no executable: {command!r}")
        elif not os.path.isfile(program) and shutil.which(program) is None:
            errors.append(f"{name}: trtexecCommand executable not found: {program}")

        for option, manifest_value, field in (
            ("--onnx", onnx_path, "onnx"),
            ("--saveEngine", engine_path, "engine"),
        ):
            values = trtexec_option_values(command, option)
            if len(values) != 1 or not values[0].strip():
                errors.append(f"{name}: trtexecCommand must record exactly one {option} path")
            elif _normalized_path(values[0]) != _normalized_path(manifest_value):
                errors.append(f"{name}: trtexecCommand {option} must match manifest {field} path")

        parsed_shapes, shape_errors = parse_trtexec_shapes(command)
        if parsed_shapes is None:
            errors.extend(f"{name}: {message}" for message in shape_errors)
            continue

        profile_input = model.get("profileShapes", {}).get("input", [])
        if isinstance(profile_input, list) and len(profile_input) == 4:
            marker = str(profile_input[0]).strip()
            if re.fullmatch(r"\+?\d+", marker):
                errors.append(
                    f"{name}: profileShapes.input[0] must denote dynamic batch (e.g. '-1'), not {marker!r}"
                )

        if not os.path.isfile(onnx_path):
            continue  # check_asset_files already reported the missing ONNX file.
        try:
            graph = onnx.load(onnx_path, load_external_data=False)
        except Exception as exc:  # onnx raises several parser/IO exception types.
            errors.append(f"{name}: cannot inspect ONNX {onnx_path}: {exc}")
            continue
        initializer_names = {initializer.name for initializer in graph.graph.initializer}
        inputs = [value for value in graph.graph.input if value.name not in initializer_names]
        if len(inputs) != 1:
            errors.append(f"{name}: expected exactly one ONNX graph input, found {len(inputs)}")
            continue
        graph_input = inputs[0]
        if not graph_input.type.HasField("tensor_type"):
            errors.append(f"{name}: ONNX input {graph_input.name!r} is not a tensor")
            continue
        tensor_type = graph_input.type.tensor_type
        if len(tensor_type.shape.dim) != 4:
            errors.append(
                f"{name}: ONNX input {graph_input.name!r} must have rank 4, "
                f"found {len(tensor_type.shape.dim)}"
            )
            continue
        onnx_dims: List[Optional[int]] = []
        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_value") and dim.dim_value > 0:
                onnx_dims.append(int(dim.dim_value))
            else:
                onnx_dims.append(None)

        if onnx_dims[0] is not None:
            errors.append(
                f"{name}: ONNX input {graph_input.name!r} batch dimension must be dynamic "
                f"for batch 1..32, found fixed {onnx_dims[0]}"
            )
        command_dims = parsed_shapes["--minShapes"][1]
        for option in SHAPE_OPTIONS:
            binding = parsed_shapes[option][0]
            if binding != graph_input.name:
                errors.append(
                    f"{name}: {option} binding {binding!r} does not match ONNX input "
                    f"{graph_input.name!r}: {onnx_path}"
                )
        for dim_index, label in ((1, "C"), (2, "H"), (3, "W")):
            fixed = onnx_dims[dim_index]
            if fixed is not None and command_dims[dim_index] != fixed:
                errors.append(
                    f"{name}: {prefix}.trtexecCommand {label}={command_dims[dim_index]} does not match "
                    f"fixed ONNX {label}={fixed} for input {graph_input.name!r}"
                )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="path to asset_manifest.json")
    parser.add_argument("--check-files", action="store_true",
                        help="compatibility flag; strict file checks are enabled by default")
    parser.add_argument("--models", default="",
                        help="comma-separated model names to check strictly")
    args = parser.parse_args()

    manifest, errors = load_manifest(args.manifest)
    selected = [item for item in args.models.split(",") if item]
    if not errors and selected:
        known = {model.get("name") for model in manifest.get("models", [])}
        for name in selected:
            if name not in known:
                errors.append(f"model not present in manifest: {name}")
    if not errors:
        # The default is strict. --check-files is retained for old invocations.
        errors.extend(validate_asset_contracts(manifest, selected or None))

    if errors:
        for error in errors:
            print(f"manifest error: {error}", file=sys.stderr)
        return 1
    print(f"manifest OK: {len(manifest.get('models', []))} model(s), "
          "assets checked (ONNX inputs, files, SHA-256)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
