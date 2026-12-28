# v0.3.0 模型资产清单（动态 batch 1..32）

`asset_manifest.example.json` 是 A/B 基准使用的资产清单模板：记录 GPU/CUDA/TensorRT/trtexec 版本、每款 ONNX 的 SHA-256、导出时使用的完整 `trtexec` 命令，以及 profile 形状（`minBatch=1`、`optBatch=16`、`maxBatch=32`，动态输入 `images:-1x3x640x640`）。示例中的哈希和路径是占位符，复制后必须替换为真实导出的资产。

## 1. 导出模型

复用仓库已有导出脚本（均为动态 batch 导出入口）：

```powershell
python tools/export_yolov8_trt.py --onnx path/to/yolov8n_detection.onnx `
  --engine assets/models/yolov8n_detection_dynamic.engine `
  --dynamic --min-batch 1 --opt-batch 16 --max-batch 32 --imgsz 640 --fp16
python tools/export_yolov8_pose.py --onnx path/to/yolov8n_pose.onnx `
  --engine assets/models/yolov8n_pose_dynamic.engine `
  --dynamic --min-batch 1 --opt-batch 16 --max-batch 32 --imgsz 640 --fp16
```

按约定覆盖 detection/pose 的 tiny/yolov8n/yolov8m 模型；清单可以增删条目，但至少应有 3 款模型的 detection+pose 组合，且每款 `maxBatch >= 32`。

## 2. 填写清单

1. 复制 `asset_manifest.example.json` 为实际清单（例如 `assets/models/asset_manifest.json`），修改 `onnx`/`engine` 路径。
2. 把导出时真实执行的 `trtexec` 命令完整写入 `trtexecCommand`（必须包含 `--minShapes=images:1x3xHxW`、`--optShapes=...`、`--maxShapes=images:32x3xHxW`）。
3. 计算 ONNX SHA-256：

   ```powershell
   Get-FileHash -Algorithm SHA256 assets/models/yolov8n_detection.onnx
   ```

   或 `python -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" <onnx>`。
4. 填写真实环境：GPU 型号、CUDA 版本、TensorRT 版本、`trtexec` 版本/路径。不以未验证的版本号填充。
5. 保留 `cases`：`batchSizes` 必须覆盖 1..32（清单检查至少包含 1 和 32），`channels` 必须包含 1/16/64，`patterns` 必须包含 `steady`/`burst`。

## 3. 校验

```powershell
python tools/model_export/validate_manifest.py assets/models/asset_manifest.json
python tools/model_export/validate_manifest.py assets/models/asset_manifest.json --check-files
```

- 默认只校验 schema（不要求本地已有模型文件）。
- `--check-files` 额外要求 ONNX 与 engine 文件存在，并校验 ONNX SHA-256。
- 校验失败时向 stderr 输出 `manifest error: ...` 并返回非零退出码。

## 4. Pose 动态导出与 golden 测试

动态 Pose 引擎应与静态 Pose 引擎分开存放，避免覆盖 legacy 单帧路径使用的引擎：

```powershell
python tools/export_yolov8_pose.py --weights yolov8n-pose.pt `
  --onnx third_party/yolov8n-pose_dynamic.onnx `
  --engine third_party/yolov8n-pose_dynamic.engine `
  --dynamic --min-batch 1 --opt-batch 16 --max-batch 32 --imgsz 640 --fp16 `
  --allow-overwrite
```

`--dynamic` 导出动态 ONNX（输入 `images: -1x3xHxW`）并构建动态 TensorRT profile；`--min-batch`、`--opt-batch`、`--max-batch` 分别设置 profile 的下限、优化点和上限。Pose 导出脚本默认不覆盖已有 `--onnx`/`--engine` 文件；只有确实需要重建同一路径时才追加 `--allow-overwrite`。

本地资产约定（生成文件不提交 Git；缺失时对应测试跳过）：

- 动态 Pose：`third_party/yolov8n-pose_dynamic.onnx`、`third_party/yolov8n-pose_dynamic.engine`
- 静态 Pose 对照：`third_party/yolov8n-pose.engine`
- golden 图像：`third_party/bus_640x640.rgb`（640x640x3 原始 RGB 字节）

| 环境变量 | 含义 | 未设置时的回退 |
| --- | --- | --- |
| `NF_GPU_TENSORRT_POSE_DYNAMIC_ENGINE` | 动态 Pose 引擎（动态 golden 与 B=1 对照测试） | `third_party/yolov8n-pose_dynamic.engine` |
| `NF_GPU_TENSORRT_POSE_STATIC_ENGINE` | 静态 Pose 引擎，供旧 `GpuPosePostprocessModule` 对照 | `third_party/yolov8n-pose.engine` |
| `NF_GPU_TENSORRT_POSE_TEST_IMAGE` | 640x640 RGB golden 图像 | `third_party/bus_640x640.rgb` |

通用 `NF_GPU_TENSORRT_ENGINE` 用于检测/通用静态推理（例如 `tiny_static.engine`），**不得**指向 Pose 引擎；Pose 静态对照只读取 `NF_GPU_TENSORRT_POSE_STATIC_ENGINE` 或默认 Pose 路径。缺少 GPU、对应引擎或测试图像时，相关测试会跳过。
