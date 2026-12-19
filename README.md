# GMX-JAX (GMX NNPot × JAX AOT)

将神经网络势能模型（首期目标 MACE）经由 JAX 离线编译为脱离 Python/PyTorch 的原生可执行包，嵌入 GROMACS TPR 并通过 PJRT C API 在 GPU 显存中常驻执行。

详细设计、验收标准与排期见 [GMX-NNPot-JAX_Construction_Plan.md](docs/GMX-NNPot-JAX_Construction_Plan.md)。

## 仓库与分支拓扑

本项目的版本隔离采用 **“单主干共享核心 + 双分支宿主适配”**：

1. **本仓库（`GMX-JAX`，共享核心）**：保持单一主干 `main`，不按 GROMACS 版本拆分支。
   - `runtime/`、`compiler/`、`schema/`、`interop/`、`tests/cross_version/` 完全不依赖 GROMACS 头文件。
   - `adapters/gmx2026/` 与 `adapters/gmx2027/` 分别维护面向两个宿主的薄适配层。
2. **GROMACS Fork 仓库（宿主构建）**：分两条远端分支，通过 `git submodule` 或固定 commit 引用本仓库的同一提交：
   - `feature/nnpot-jax-2026`：基于 `v2026.4`（`6c69f720aa7378fddfee67f99d51aff21ccfb0a2`），首个开发与生产验收基线。
   - `feature/nnpot-jax-2027`：基于 `v2027-beta`（`7fd5363022be3fd010b92d7095a414b75b9ec301`），并列接口测试目标。

## 目录结构

```text
GMX-JAX/
├── CMakeLists.txt                   # 顶层 CMake 入口（纯 C/C++ 核心与探针）
├── docs/
│   └── GMX-NNPot-JAX_Construction_Plan.md
├── schema/                          # CompileRequest、model_spec 与二进制包格式定义
├── runtime/                         # 脱离 Python 的原生运行库（版本化 C ABI）
│   ├── include/gmx_nnpot_aot.h
│   └── src/
├── compiler/                        # Python 端导入器、JAX lowering、参考夹具
│   ├── pyproject.toml
│   └── nnpot_aot/
├── interop/                         # P0 独立实验探针（B1 跨进程 AOT / B2 CUDA-PJRT 互操作）
│   ├── b1_aot_probe.cpp
│   └── b2_cuda_probe.cpp
├── adapters/
│   ├── gmx2026/                     # GROMACS 2026.4 宿主适配层骨架
│   └── gmx2027/                     # GROMACS 2027 宿主适配层骨架
├── tests/
│   └── cross_version/               # 跨版本数值对拍、解析势参考帧与边界用例
└── benchmarks/                      # 吞吐、驻留、回本步数基准脚本
```

## 当前施工阶段（P0）

在修改 GROMACS 宿主前，先完成三个独立 P0 停止条件：
- **A1 模型保真**：解析双体势 + 真实 MACE checkpoint 在 Torch / JAX 同图与跨盒建图下的能量、力、应变导数对齐。
- **B1 跨进程 AOT**：`interop/b1_aot_probe.cpp` 验证 `Client_Compile → Executable_Serialize` 与脱离 Python/缓存的冷加载 `Executable_DeserializeAndLoad → Execute`。
- **B2 显存互操作**：`interop/b2_cuda_probe.cpp` 验证 `CUDA 写入 → PJRT 借用视图（禁用 donation） → CUDA 设备端累加`。

## 在 Linux 上构建探针（示例）

需要 OpenXLA 提供的 `pjrt_c_api.h` 所在目录：

```bash
cmake -S . -B build \
  -DGMX_NNPOT_AOT_BUILD_INTEROP=ON \
  -DPJRT_INCLUDE_DIR=/path/to/xla/xla/pjrt/c
cmake --build build -j
```
