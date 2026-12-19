# AGENTS.md — Nexusflow-gpu 扩展开发规则

本仓库是基于 [NexusFlow](https://github.com/yangzeelong/NexusFlow) 的 GPU 扩展工程，遵循 `NexusFlow/extensions/README.md` 的扩展规范，同时支持独立仓库（`NexusFlow/` 作为 Git Submodule）与树内挂载（`-DNEXUSFLOW_EXTENSIONS=gpu`）双模式构建。

## 1. 仓库与子模块边界

- **`NexusFlow/` 为只读上游 Submodule**：不要在 `NexusFlow/` 内做 GPU 专属修改；核心框架不得包含任何扩展专属代码。
- **不自动 `git commit`**：除非用户明确要求提交，否则所有改动留在工作区。

## 2. 必须遵守的 NexusFlow 核心契约

1. **零拷贝显存载荷与显式 `CloneAble<T>`**：`Message` 拷贝/广播只共享 `shared_ptr` Holder；需要独立显存副本时特化 `nexusflow::CloneAble<T>`。
2. **禁止修改 `MessageMeta`**：帧号、PTS、Stream/Event 等 GPU 元数据必须放在自定义 Payload 中。
3. **单消息单输出（ADR-0004）**：`Module::Process()` 每次调用至多发射一条逻辑输出；批处理通过 `GpuBatch` Payload 聚合传递。
4. **同步 `Stop()` 可中断**：解码阻塞与 GPU 同步等待不可无限死等；源模块等待无帧时调用 `ReportBlockedWaitEnded()`。
5. **指标规范**：通过 `GetContext()->GetMetrics()` 上报，带模块名前缀，计数用 `*Total`，耗时用 `*Ms`。

## 3. 构建与测试

- 构建目录固定为 `build/`。
- 每次改动后需验证：
  ```powershell
  cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Release
  cmake --build build --config Release --parallel 16
  .\build\tests\Release\nexusflow_gpu_tests.exe
  ```
- 启用 CUDA 构建：追加 `-DNF_GPU_ENABLE_CUDA=ON`。
