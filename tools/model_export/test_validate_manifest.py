#!/usr/bin/env python3
"""Unit tests for schema-only manifests and the strict CLI asset validator."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.model_export.manifest_utils import validate_manifest  # noqa: E402
from tools.model_export.validate_manifest import validate_asset_contracts  # noqa: E402

try:
    import onnx
    from onnx import TensorProto, helper
except ImportError:  # pragma: no cover - reported as skips on machines without onnx
    onnx = None
    TensorProto = None
    helper = None

CLI = Path(__file__).with_name("validate_manifest.py")


def _write_onnx(path: Path, input_name: str, dims) -> None:
    output_name = "output0" if input_name == "images" else "mul_out"
    graph = helper.make_graph(
        [helper.make_node("Identity", [input_name], [output_name], name="identity")],
        "synthetic-metadata-only",
        [helper.make_tensor_value_info(input_name, TensorProto.FLOAT, dims)],
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, dims)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def _manifest(
    onnx_path: str,
    engine_path: str,
    program: str,
    binding: str,
    shape_tail: str,
    *,
    profile_input=None,
    min_batch: int = 1,
    opt_batch: int = 16,
    max_batch: int = 32,
    name: str = "tiny-detection",
):
    profile_input = profile_input or ["-1", *shape_tail.split("x")]
    return {
        "schemaVersion": 1,
        "environment": {
            "gpu": "synthetic-unit-test",
            "cuda": "synthetic-unit-test",
            "tensorrt": "synthetic-unit-test",
            "trtexec": "synthetic-unit-test",
        },
        "models": [{
            "name": name,
            "task": "detection",
            "onnx": onnx_path,
            "engine": engine_path,
            "onnxSha256": hashlib.sha256(Path(onnx_path).read_bytes()).hexdigest()
            if Path(onnx_path).is_file() else "0" * 64,
            "profileShapes": {
                "input": profile_input,
                "minBatch": min_batch,
                "optBatch": opt_batch,
                "maxBatch": max_batch,
            },
            "trtexecCommand": (
                f'"{program}" --onnx="{onnx_path}" --saveEngine="{engine_path}" '
                f"--minShapes={binding}:{min_batch}x{shape_tail} "
                f"--optShapes={binding}:{opt_batch}x{shape_tail} "
                f"--maxShapes={binding}:{max_batch}x{shape_tail}"
            ),
        }],
        "cases": {
            "batchSizes": [1, 2, 16, 32],
            "channels": [1, 16, 64],
            "patterns": ["steady", "burst"],
        },
    }


def _run_cli(manifest_path: Path):
    return subprocess.run(
        [sys.executable, str(CLI), str(manifest_path)],
        cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
    )


@unittest.skipUnless(onnx is not None, "onnx package is required")
class ManifestSchemaTests(unittest.TestCase):
    def test_schema_accepts_tiny_input_and_detection_images(self):
        shape_only = "tiny.onnx"
        base = _manifest(shape_only, "tiny.engine", "trtexec", "input", "3x4x4")
        # Schema validation deliberately does not touch the files; this is the
        # smoke-fixture path, not evidence that a real asset was checked.
        base["models"][0]["onnxSha256"] = "0" * 64
        self.assertEqual(validate_manifest(base), [])
        detection = base["models"][0]
        detection.update({
            "onnx": "yolov8n.onnx",
            "engine": "yolov8n.engine",
            "profileShapes": {
                "input": ["-1", "3", "640", "640"],
                "minBatch": 1, "optBatch": 16, "maxBatch": 32,
            },
            "trtexecCommand": (
                "trtexec --minShapes=images:1x3x640x640 "
                "--optShapes=images:16x3x640x640 --maxShapes=images:32x3x640x640"
            ),
        })
        self.assertEqual(validate_manifest(base), [])

    def test_schema_accepts_smoke_fixture_shape_with_integer_profile_input(self):
        model = _manifest("missing.onnx", "missing.engine", "trtexec", "images", "3x640x640")["models"][0]
        model["profileShapes"] = {
            "input": [1, 3, 640, 640], "minBatch": 1, "optBatch": 1, "maxBatch": 32,
        }
        model["onnxSha256"] = "0" * 64
        model["trtexecCommand"] = (
            "trtexec --minShapes=images:1x3x640x640 "
            "--optShapes=images:1x3x640x640 --maxShapes=images:32x3x640x640"
        )
        manifest = _manifest("missing.onnx", "missing.engine", "trtexec", "images", "3x640x640")
        manifest["models"][0] = model
        self.assertEqual(validate_manifest(manifest), [])

    def test_schema_rejects_inconsistent_binding_batch_and_profile(self):
        manifest = _manifest("missing.onnx", "missing.engine", "trtexec", "images", "3x640x640")
        model = manifest["models"][0]
        model["onnxSha256"] = "0" * 64
        model["trtexecCommand"] = model["trtexecCommand"].replace(
            "--maxShapes=images:", "--maxShapes=input:"
        )
        errors = validate_manifest(manifest)
        self.assertTrue(any("same input binding" in error for error in errors), errors)

        model = _manifest("missing.onnx", "missing.engine", "trtexec", "images", "3x640x640")["models"][0]
        model["onnxSha256"] = "0" * 64
        model["trtexecCommand"] = model["trtexecCommand"].replace(
            "--maxShapes=images:32x", "--maxShapes=images:16x"
        )
        model["profileShapes"]["maxBatch"] = 16
        errors = validate_manifest({**manifest, "models": [model]})
        self.assertTrue(any("maxShapes batch must be >= 32" in error for error in errors), errors)

        model = _manifest("missing.onnx", "missing.engine", "trtexec", "input", "3x4x4")["models"][0]
        model["onnxSha256"] = "0" * 64
        model["profileShapes"]["input"] = ["-1", "3", "640", "640"]
        errors = validate_manifest({**manifest, "models": [model]})
        self.assertTrue(any("must match trtexecCommand CxHxW" in error for error in errors), errors)


@unittest.skipUnless(onnx is not None, "onnx package is required")
class StrictValidatorTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.program = self.tmp / "trtexec.exe"
        self.program.write_bytes(b"synthetic executable fixture; not run by validator")
        self.tiny_onnx = self.tmp / "tiny.onnx"
        _write_onnx(self.tiny_onnx, "input", ["batch", 3, 4, 4])
        self.tiny_engine = self.tmp / "tiny.engine"
        self.tiny_engine.write_bytes(b"synthetic engine fixture; not loaded")
        self.det_onnx = self.tmp / "detection.onnx"
        _write_onnx(self.det_onnx, "images", ["batch", 3, "height", "width"])
        self.det_engine = self.tmp / "detection.engine"
        self.det_engine.write_bytes(b"synthetic engine fixture; not loaded")

    def tearDown(self):
        self._tmp.cleanup()

    def tiny_manifest(self):
        return _manifest(str(self.tiny_onnx), str(self.tiny_engine), str(self.program), "input", "3x4x4")

    def detection_manifest(self):
        return _manifest(
            str(self.det_onnx), str(self.det_engine), str(self.program), "images",
            "3x640x640", name="yolov8n-detection",
        )

    def test_strict_cli_accepts_synthetic_tiny_and_detection(self):
        manifest = self.tiny_manifest()
        manifest["models"].append(self.detection_manifest()["models"][0])
        manifest_path = self.tmp / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(validate_manifest(manifest), [])
        self.assertEqual(validate_asset_contracts(manifest), [])
        result = _run_cli(manifest_path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("manifest OK: 2 model(s)", result.stdout)
        self.assertIn("assets checked", result.stdout)

    def test_strict_rejects_binding_mismatch_even_when_schema_passes(self):
        manifest = _manifest(str(self.tiny_onnx), str(self.tiny_engine), str(self.program), "images", "3x4x4")
        # Fixed CxHxW already match; the schema-only layer intentionally accepts
        # this, while the strict ONNX layer must reject the wrong binding name.
        self.assertEqual(validate_manifest(manifest), [])
        errors = validate_asset_contracts(manifest)
        self.assertTrue(any("does not match ONNX input 'input'" in error for error in errors), errors)
        manifest_path = self.tmp / "wrong-binding.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        result = _run_cli(manifest_path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("does not match ONNX input 'input'", result.stderr)

    def test_strict_rejects_fixed_dimension_and_static_batch_mismatch(self):
        wrong_size = _manifest(
            str(self.tiny_onnx), str(self.tiny_engine), str(self.program), "input",
            "3x640x640", profile_input=["-1", "3", "640", "640"],
        )
        self.assertEqual(validate_manifest(wrong_size), [])
        errors = validate_asset_contracts(wrong_size)
        self.assertTrue(any("fixed ONNX H=4" in error for error in errors), errors)

        static_onnx = self.tmp / "static.onnx"
        static_engine = self.tmp / "static.engine"
        _write_onnx(static_onnx, "input", [1, 3, 4, 4])
        static_engine.write_bytes(b"synthetic engine fixture; not loaded")
        static_batch = _manifest(
            str(static_onnx), str(static_engine), str(self.program), "input", "3x4x4"
        )
        errors = validate_asset_contracts(static_batch)
        self.assertTrue(any("batch dimension must be dynamic" in error for error in errors), errors)

    def test_strict_rejects_missing_files_bad_paths_and_missing_program(self):
        missing_engine = self.tiny_manifest()
        missing_engine["models"][0]["engine"] = str(self.tmp / "absent.engine")
        errors = validate_asset_contracts(missing_engine)
        self.assertTrue(any("engine not found" in error for error in errors), errors)
        self.assertTrue(any("--saveEngine must match manifest engine path" in error for error in errors), errors)

        missing_onnx = self.tiny_manifest()
        missing_onnx["models"][0]["onnx"] = str(self.tmp / "absent.onnx")
        self.assertTrue(any("ONNX not found" in error for error in validate_asset_contracts(missing_onnx)))

        mismatched = self.tiny_manifest()
        mismatched["models"][0]["trtexecCommand"] = mismatched["models"][0]["trtexecCommand"].replace(
            str(self.tiny_onnx), str(self.det_onnx)
        )
        errors = validate_asset_contracts(mismatched)
        self.assertTrue(any("--onnx must match manifest onnx path" in error for error in errors), errors)

        bad_program = self.tiny_manifest()
        bad_program["models"][0]["trtexecCommand"] = bad_program["models"][0]["trtexecCommand"].replace(
            f'"{self.program}"', f'"{self.tmp / "no-such-trtexec.exe"}"'
        )
        errors = validate_asset_contracts(bad_program)
        self.assertTrue(any("executable not found" in error for error in errors), errors)

    def test_real_manifest_strict_positive_and_negative_examples(self):
        manifest_path = REPO_ROOT / "docs" / "v0.3.0" / "asset-manifest.json"
        if not manifest_path.is_file():
            self.skipTest("real asset manifest is not generated yet")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        names = {model["name"] for model in manifest.get("models", [])}
        for required in ("tiny-detection", "yolov8n-detection", "yolov8m-detection"):
            self.assertIn(required, names)
        for model in manifest["models"]:
            for key in ("onnx", "engine"):
                if not (REPO_ROOT / model[key]).is_file():
                    self.skipTest(f"real asset not present: {model[key]}")
        result = _run_cli(manifest_path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("manifest OK", result.stdout)

        tiny = next(model for model in manifest["models"] if model["name"] == "tiny-detection")
        wrong_name = json.loads(json.dumps(manifest))
        tiny_clone = next(model for model in wrong_name["models"] if model["name"] == "tiny-detection")
        tiny_clone["trtexecCommand"] = tiny_clone["trtexecCommand"].replace(
            "minShapes=input:", "minShapes=images:"
        ).replace("optShapes=input:", "optShapes=images:").replace(
            "maxShapes=input:", "maxShapes=images:"
        )
        wrong_path = self.tmp / "real-wrong-binding.json"
        wrong_path.write_text(json.dumps(wrong_name), encoding="utf-8")
        result = _run_cli(wrong_path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("does not match ONNX input 'input'", result.stderr)

        wrong_size = json.loads(json.dumps(manifest))
        tiny_clone = next(model for model in wrong_size["models"] if model["name"] == "tiny-detection")
        tiny_clone["trtexecCommand"] = tiny_clone["trtexecCommand"].replace("x3x4x4", "x3x640x640")
        tiny_clone["profileShapes"]["input"] = ["-1", "3", "640", "640"]
        size_path = self.tmp / "real-wrong-fixed-size.json"
        size_path.write_text(json.dumps(wrong_size), encoding="utf-8")
        result = _run_cli(size_path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("fixed ONNX H=4", result.stderr)


if __name__ == "__main__":
    unittest.main()
