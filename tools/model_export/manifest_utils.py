"""Shared validation helpers for v0.3.0 model-inference A/B asset manifests."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

ALLOWED_TASKS = {"detection", "pose", "classification"}
REQUIRED_BATCH_VALUES = (1, 32)
REQUIRED_CHANNELS = (1, 16, 64)
REQUIRED_PATTERNS = ("steady", "burst")
SHAPE_OPTIONS = ("--minShapes", "--optShapes", "--maxShapes")


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def trtexec_option_values(command: str, option: str) -> List[str]:
    """Extract values for a --flag=value or --flag value option without splitting paths."""
    pattern = (
        r"(?:^|\s)" + re.escape(option) +
        r"(?:\s*=\s*|\s+)(?:\"([^\"]*)\"|'([^']*)'|(\S+))"
    )
    return [double or single or bare for double, single, bare in re.findall(pattern, command)]


def parse_trtexec_shapes(command: str) -> Tuple[Optional[Dict[str, Tuple[str, List[int]]]], List[str]]:
    """Parse one-binding min/opt/max profiles and enforce batch 1/opt/>=32."""
    errors: List[str] = []
    parsed: Dict[str, Tuple[str, List[int]]] = {}
    for option in SHAPE_OPTIONS:
        values = trtexec_option_values(command, option)
        if len(values) != 1:
            errors.append(f"trtexecCommand must record exactly one {option}=<input>:<N>CxHxW")
            continue
        entries = [entry.strip() for entry in values[0].split(",")]
        if len(entries) != 1 or ":" not in entries[0]:
            errors.append(f"trtexecCommand {option} must bind exactly one input as <name>:<N>x<C>x<H>x<W>")
            continue
        binding, dims_text = entries[0].rsplit(":", 1)
        dims = dims_text.lower().split("x")
        if not binding.strip() or len(dims) != 4 or any(not dim.isdigit() or int(dim) < 1 for dim in dims):
            errors.append(f"trtexecCommand {option} has invalid shape {values[0]!r}")
            continue
        parsed[option] = (binding.strip(), [int(dim) for dim in dims])
    if len(parsed) != len(SHAPE_OPTIONS):
        return None, errors
    bindings = {item[0] for item in parsed.values()}
    if len(bindings) != 1:
        errors.append("trtexecCommand minShapes/optShapes/maxShapes must use the same input binding")
    non_batch = {tuple(item[1][1:]) for item in parsed.values()}
    if len(non_batch) != 1:
        errors.append("trtexecCommand minShapes/optShapes/maxShapes must keep CxHxW unchanged")
    min_dims = parsed["--minShapes"][1]
    opt_dims = parsed["--optShapes"][1]
    max_dims = parsed["--maxShapes"][1]
    if min_dims[0] != 1:
        errors.append("trtexecCommand minShapes batch must be 1")
    if max_dims[0] < 32:
        errors.append("trtexecCommand maxShapes batch must be >= 32")
    if not (min_dims[0] <= opt_dims[0] <= max_dims[0]):
        errors.append("trtexecCommand shapes must satisfy min batch <= opt batch <= max batch")
    return (None if errors else parsed), errors


def validate_manifest(manifest: Dict[str, Any]) -> List[str]:
    """Return human-readable schema errors; an empty list means valid."""
    errors: List[str] = []
    if not isinstance(manifest, dict):
        return ["manifest root must be a JSON object"]
    if manifest.get("schemaVersion") != 1:
        errors.append("schemaVersion must be 1")

    environment = manifest.get("environment")
    if not isinstance(environment, dict):
        errors.append("environment must be an object")
    else:
        for key in ("gpu", "cuda", "tensorrt", "trtexec"):
            if not _nonempty_str(environment.get(key)):
                errors.append(f"environment.{key} must be a non-empty string")

    models = manifest.get("models")
    if not isinstance(models, list) or not models:
        errors.append("models must be a non-empty array")
        models = []
    seen_names = set()
    for index, model in enumerate(models):
        prefix = f"models[{index}]"
        if not isinstance(model, dict):
            errors.append(f"{prefix} must be an object")
            continue
        name = model.get("name")
        if not _nonempty_str(name):
            errors.append(f"{prefix}.name must be a non-empty string")
        elif name in seen_names:
            errors.append(f"{prefix}.name duplicates {name!r}")
        else:
            seen_names.add(name)
        if model.get("task") not in ALLOWED_TASKS:
            errors.append(f"{prefix}.task must be one of {sorted(ALLOWED_TASKS)}")
        for key in ("onnx", "engine", "trtexecCommand"):
            if not _nonempty_str(model.get(key)):
                errors.append(f"{prefix}.{key} must be a non-empty string")
        if not _is_sha256(model.get("onnxSha256")):
            errors.append(f"{prefix}.onnxSha256 must be a 64-character hex string")
        profile = model.get("profileShapes")
        if not isinstance(profile, dict):
            errors.append(f"{prefix}.profileShapes must be an object")
        else:
            input_shape = profile.get("input")
            if not isinstance(input_shape, list) or len(input_shape) != 4:
                errors.append(f"{prefix}.profileShapes.input must be [N,C,H,W]")
            for key in ("minBatch", "optBatch", "maxBatch"):
                if not isinstance(profile.get(key), int):
                    errors.append(f"{prefix}.profileShapes.{key} must be an integer")
            min_batch = profile.get("minBatch")
            opt_batch = profile.get("optBatch")
            max_batch = profile.get("maxBatch")
            if all(isinstance(v, int) for v in (min_batch, opt_batch, max_batch)):
                if not (1 <= min_batch <= opt_batch <= max_batch):
                    errors.append(f"{prefix}.profileShapes batch order must be 1 <= min <= opt <= max")
                if min_batch != 1 or max_batch < 32:
                    errors.append(f"{prefix}.profileShapes must cover dynamic batch 1..32")
        command = model.get("trtexecCommand")
        if _nonempty_str(command):
            parsed_shapes, shape_errors = parse_trtexec_shapes(command)
            errors.extend(f"{prefix}.{message}" for message in shape_errors)
            if parsed_shapes is not None and isinstance(profile, dict):
                profile_input = profile.get("input")
                if isinstance(profile_input, list) and len(profile_input) == 4:
                    command_dims = next(iter(parsed_shapes.values()))[1]
                    if any(str(profile_input[i]).strip() != str(command_dims[i]) for i in (1, 2, 3)):
                        errors.append(f"{prefix}.profileShapes.input must match trtexecCommand CxHxW")
                batches = {key: parsed_shapes[key][1][0] for key in SHAPE_OPTIONS}
                for profile_key, command_key in (
                    ("minBatch", "--minShapes"),
                    ("optBatch", "--optShapes"),
                    ("maxBatch", "--maxShapes"),
                ):
                    value = profile.get(profile_key)
                    if isinstance(value, int) and value != batches[command_key]:
                        errors.append(
                            f"{prefix}.profileShapes.{profile_key} must match trtexecCommand {command_key} batch"
                        )

    cases = manifest.get("cases")
    if not isinstance(cases, dict):
        errors.append("cases must be an object")
    else:
        batch_sizes = cases.get("batchSizes")
        if not isinstance(batch_sizes, list) or not batch_sizes:
            errors.append("cases.batchSizes must be a non-empty array")
        else:
            for batch in batch_sizes:
                if not isinstance(batch, int) or isinstance(batch, bool) or not (1 <= batch <= 32):
                    errors.append("cases.batchSizes values must be integers in 1..32")
                    break
            for required_batch in REQUIRED_BATCH_VALUES:
                if required_batch not in batch_sizes:
                    errors.append(f"cases.batchSizes must include {required_batch}")
        channels = cases.get("channels")
        if not isinstance(channels, list) or not channels:
            errors.append("cases.channels must be a non-empty array")
        else:
            for channel in channels:
                if not isinstance(channel, int) or isinstance(channel, bool) or channel < 1:
                    errors.append("cases.channels values must be positive integers")
                    break
            for required_channel in REQUIRED_CHANNELS:
                if required_channel not in channels:
                    errors.append(f"cases.channels must include {required_channel}")
        patterns = cases.get("patterns")
        if not isinstance(patterns, list) or not patterns:
            errors.append("cases.patterns must be a non-empty array")
        else:
            for pattern in patterns:
                if not _nonempty_str(pattern):
                    errors.append("cases.patterns values must be non-empty strings")
                    break
            for required_pattern in REQUIRED_PATTERNS:
                if required_pattern not in patterns:
                    errors.append(f"cases.patterns must include {required_pattern!r}")
    return errors


def load_manifest(path: str) -> Tuple[Dict[str, Any], List[str]]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as exc:
        return {}, [f"cannot load manifest {path}: {exc}"]
    return manifest, validate_manifest(manifest)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_asset_files(manifest: Dict[str, Any], selected_models: Optional[List[str]] = None) -> List[str]:
    """Validate ONNX/engine existence and ONNX SHA-256 (engine is produced locally)."""
    errors: List[str] = []
    for model in manifest.get("models", []):
        if selected_models and model.get("name") not in selected_models:
            continue
        name = model.get("name", "<unknown>")
        onnx_path = model.get("onnx", "")
        engine_path = model.get("engine", "")
        if not os.path.isfile(onnx_path):
            errors.append(f"{name}: ONNX not found: {onnx_path}")
        elif _is_sha256(model.get("onnxSha256")) and sha256_file(onnx_path).lower() != model["onnxSha256"].lower():
            errors.append(f"{name}: ONNX SHA-256 mismatch: {onnx_path}")
        if not os.path.isfile(engine_path):
            errors.append(f"{name}: engine not found: {engine_path}")
    return errors
