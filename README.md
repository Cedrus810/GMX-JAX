# GMX-JAX (GMX NNPot × JAX AOT)

将神经网络势能模型（首期目标 MACE）经由 JAX 离线编译为脱离 Python/PyTorch 的原生可执行包，嵌入 GROMACS TPR 并通过 PJRT C API 在 GPU 显存中常驻执行。

详细设计、验收标准与排期见 [GMX-NNPot-JAX_Construction_Plan.md](docs/GMX-NNPot-JAX_Construction_Plan.md)。

## 从仓库根目录运行 P0

Linux x86_64，使用 CMake 3.20+、GCC/G++（C++20）、OpenSSL 开发包、curl、tar、unzip、sha256sum。首次运行联网获取 PJRT 头文件和对应插件，脚本会核对 SHA-256。按已安装的 CUDA Toolkit 版本选一条。GPU 需 NVIDIA 驱动、nvidia-smi、CUDA 运行库、cuDNN 和工具链，限一张可见 GPU。

```bash
bash experiment.sh cpu
INTEROP=1 bash experiment.sh cuda12
INTEROP=1 bash experiment.sh cuda13
```

默认在 out/ 下缓存插件和保存每次运行的独立目录。设置 `GMX_JAX_OUT=/absolute/path` 可把所有构建和结果放在仓库外。成功需退出码 0 且运行目录存在 EXPERIMENT_PASS。详见 [运行与复验](docs/START.md)。

[公开 C ABI](runtime/include/gmx_nnpot_aot.h) 已有同步主机实现。当前 MP-small 为三原子 O–H–H 固定图。GPU 冷加载、显存互操作和正式 TPR/mdrun 集成仍待实机验收。

## 已验证范围

| 验证项 | WSL CPU 结果 |
|---|---|
| [Torch 与 JAX 对照](tests/cross_version/prepared/parity.json) | MP-small 固定水分子，100 帧通过 |
| [桌面仓库原生回放](docs/evidence/desktop-cpu.log) | 232 次双体势和 100 帧 MP-small 通过。独立加法探针冷加载时记录到 0 次编译调用 |
| [宿主接口](adapters/common/gmx_bridge.hpp) | 2026.4 和 2027-beta 的单、双精度测试均通过。最大力误差分别为 0.03963 和 0.000499 kJ/mol/nm |
| [GROMACS 2026.4 原版单元测试](docs/evidence/ctest26.log) | NNPotAppliedForcesUnitTest 通过，1/1。该测试使用上游 Torch 后端，不覆盖 JAX 在 mdrun 内的执行 |

## 仓库与分支拓扑

本项目的版本隔离采用 **“单主干共享核心 + 双分支宿主适配”**：

1. **本仓库（`GMX-JAX`，共享核心）**：保持单一主干 `main`，不按 GROMACS 版本拆分支。
   - `runtime/`、`compiler/`、`schema/`、`interop/`、`tests/cross_version/` 完全不依赖 GROMACS 头文件。
   - `adapters/gmx2026/` 与 `adapters/gmx2027/` 分别维护面向两个宿主的头文件与版本差异。`adapters/common/` 共享宿主侧检查与回写逻辑。
2. **GROMACS Fork 仓库（宿主构建）**：分两条远端分支，通过 `git submodule` 或固定 commit 引用本仓库的同一提交：
   - `feature/nnpot-jax-2026`：基于 `v2026.4`（`6c69f720aa7378fddfee67f99d51aff21ccfb0a2`），首个开发与生产验收基线。
   - `feature/nnpot-jax-2027`：基于 `v2027-beta`（`7fd5363022be3fd010b92d7095a414b75b9ec301`），并列接口测试目标。

## 目录结构

```text
GMX-JAX/
├── experiment.sh                    # 完整 P0 入口，默认包含固定 MP-small
├── run.sh                           # 构建、冷加载、回放及宿主检查
├── CMakeLists.txt                   # 顶层 CMake 入口（纯 C/C++ 核心与探针）
├── docs/
│   ├── START.md                     # 环境、复验和限制
│   ├── evidence/                    # CPU 回放与上游 CTest 日志
│   └── GMX-NNPot-JAX_Construction_Plan.md
├── schema/                          # CompileRequest、model_spec 与二进制包格式定义
├── runtime/                         # 脱离 Python 的原生运行库（版本化 C ABI）
│   ├── include/gmx_nnpot_aot.h
│   └── src/
├── compiler/                        # Python 端导入器、JAX lowering、参考夹具
│   ├── pyproject.toml
│   ├── pack.cpp                     # 目标设备离线打包器
│   ├── mace/                        # 真实模型转换与保真检查
│   ├── pair/                        # 双体势生成与数值测试
│   └── nnpot_aot/
├── interop/                         # P0 独立实验探针（B1 跨进程 AOT / B2 CUDA-PJRT 互操作）
│   ├── b1_aot_probe.cpp
│   └── b2_cuda_probe.cpp
├── adapters/
│   ├── common/                      # 周期镜像、邻居、重排与力回写
│   ├── gmx2026/                     # 2026.4 头文件、IForceProvider 示例和上游测试入口
│   └── gmx2027/                     # 2027-beta 头文件和适配说明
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
