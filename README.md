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

默认在 out/ 下缓存插件和保存每次运行的独立目录。设置 `GMX_JAX_OUT=/absolute/path` 可把所有构建和结果放在仓库外。成功需退出码 0 且运行目录存在 EXPERIMENT_PASS。

[公开 C ABI](runtime/include/gmx_nnpot_aot.h) 0.2 有主机（fp64，调试用）和 GPU（fp32）两条路径。P0 流程里的 MP-small 是三原子 O–H–H 固定图。B1 冷加载、B2 同步版和异步版已在 RTX 2080 Ti（CUDA 13）通过。设计稿指定的 4090/3090 验收仍待实机验收。GROMACS 2026.4 内的 C1–C3 主机参考路径已打通：grompp 编译并嵌入单文件 TPR，mdrun 冷加载、不编译。C1–C3 是没有 GPU 时写的 fp64 CPU 调试路径。生产路径是端到端 fp32 的 GPU 路径：grompp 按体系现场导出和编译，普通步坐标和力都留在显存。MACE MP-small 水盒子已在 2080 Ti 和 5090 上跑通，最大 5184 原子。

## 当前性能（2026-12-22）

MACE MP-small，fp32，dt 0.5 fs。倍数按只算模型的时间比。

| 原子数（水盒子） | RTX 2080 Ti，mdrun | RTX 5090，mdrun | RTX 5090，ns/天 | 比标准 Torch MACE 快（5090） | 比 cuequivariance 加速版快（5090） |
|---|---|---|---|---|---|
| 648 | 7.4 ms/步 | 2.04 ms/步 | 21.2 | 8.4 倍 | 3.7 倍 |
| 1296 | 14–16 ms/步 | 3.74 ms/步 | 11.5 | 8.9 倍 | 2.0 倍 |
| 5184 | 没测（只算模型 50.4 ms） | 14.08 ms/步 | 3.1 | 9.8 倍 | 1.6 倍 |

## 已验证范围

| 验证项 | 结果（未注明的为 WSL CPU） |
|---|---|
| [Torch 与 JAX 对照](tests/cross_version/prepared/parity.json) | MP-small 固定水分子，100 帧通过 |
| [桌面仓库原生回放](docs/evidence/desktop-cpu.log) | 232 次双体势和 100 帧 MP-small 通过。独立加法探针冷加载时记录到 0 次编译调用 |
| [宿主接口](adapters/common/gmx_bridge.hpp) | 2026.4 和 2027-beta 的单、双精度测试均通过。最大力误差分别为 0.03963 和 0.000499 kJ/mol/nm |
| RTX 2080 Ti，CUDA 13（2026-12-21） | `INTEROP=1 bash experiment.sh cuda13` 通过：B1 compile_calls=0，双体势与 MP-small 回放和四组宿主检查的数值与 CPU 相同，B2 同步版和异步版各 10000 步通过，异步版主线程每步无阻塞（Nsight Systems 核对） |
| GROMACS 2026.4 fork 内 AOT（C1–C3，2026-12-21） | grompp 编译并嵌包，mdrun 冷加载；MP-small 水分子 rerun 100 帧与 Torch 相比，GROMACS 双精度 max\|ΔF\| 8.9e-4 kJ/mol/nm，GROMACS 混合精度 0.040（模型程序均为 fp64）；NVE 2000 步能量守恒；CPU 和 CUDA 目标都通过，两者力差 1.2e-11 |
| GPU fp32 路径，mdrun 内（2026-12-22，2080 Ti） | 2000 步轨迹与 CPU 双精度逐帧对力，相对 L2 最大 8.6e-4；20000 步 NVE 总能量斜率 -0.001 kJ/mol/ps |
| MACE MP-small 216 个水，mdrun 内（2026-12-22，2080 Ti） | NVT、NVE 各 2 ps，42 帧对 Torch fp64，力相对 L2 最大 2.4e-5；NVE 总能量斜率 0.44 ± 0.33 kJ/mol/ps。RTX 5090 上同样通过。提速后的版本另跑了 5 ps NVE，漂移来自 0.5 fs 步长，减半后降到约 1/6 |
| 对比 GROMACS 自带 Torch 接口（2026-12-22，2080 Ti，MP-small，fp32） | mdrun 整步：648 原子 64.4 → 7.4 ms/步，1296 原子 125.7 → 14–16 ms/步，约 8 倍；力的误差相当 |
| 对比 cuequivariance 加速的 Torch MACE（2026-12-22，只算模型） | 648、1296、5184 原子：2080 Ti 上快约 6.5、3.7、1.6 倍，RTX 5090 上快 3.7、2.0、1.6 倍 |
| RTX 5090（fulda，2026-12-22） | grompp、mdrun、对力、NVE 全流程通过；修复了 TF32 造成的精度损失 |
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
│   ├── evidence/                    # CPU 回放与上游 CTest 日志
│   └── GMX-NNPot-JAX_Construction_Plan.md
├── schema/                          # CompileRequest、model_spec 与二进制包格式定义
├── runtime/                         # 脱离 Python 的原生运行库（版本化 C ABI）
│   ├── include/gmx_nnpot_aot.h
│   └── src/
├── compiler/                        # Python 端导入器、JAX lowering、参考夹具
│   ├── pyproject.toml
│   ├── aot_compile.py               # grompp 调用的编译驱动（编译、打包、冷加载自检）
│   ├── export_gpu.py                # 按原子列表和边容量导出（GPU 路径）
│   ├── ir_f32.py                    # f64 IR 转 fp32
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
├── benchmarks/                      # 吞吐、驻留、回本步数的必报指标清单（脚本待补）
├── experiments/                     # 本地实验目录（不入库）
└── out/                             # 插件缓存和每次运行的目录（不入库）
```

## 当前施工阶段（2026-12-22）

工单编号见设计稿。

| 工单 | 状态 | 说明 |
|---|---|---|
| A1 模型保真 | fp64、fp32 通过 | 双体势；MP-small O–H–H 100 帧 |
| B1 跨进程 AOT | 2080 Ti 通过 | 4090/3090 未测 |
| B2 显存互操作 | 2080 Ti 通过 | 同步版和异步版。探针是玩具程序，未接模型 |
| C1–C3 TPR 与主机参考路径 | 2026.4 通过 | 模型程序为 fp64；代码在 fork 分支 feature/nnpot-jax-2026 |
| D1–D3 常驻路径 | 跑通 | fp32，普通步无主机往返；MACE MP-small 水盒子跑通，最大 5184 原子。截断裁剪在显存里做。候选对仍由主机搜索 |
| E1–E3 发布验收 | 未开始 | |
| 2027 适配 | 仅宿主接口测试 | mdrun 内未接入 |
| F 系列 | 未开始 | |

## 在 Linux 上构建探针（示例）

需要 OpenXLA 提供的 `pjrt_c_api.h` 所在目录：

```bash
cmake -S . -B build \
  -DGMX_NNPOT_AOT_BUILD_INTEROP=ON \
  -DPJRT_INCLUDE_DIR=/path/to/xla/xla/pjrt/c
cmake --build build -j
```

## 许可证

本项目的原创代码采用 [MIT 许可证](LICENSE)。随仓库分发的第三方代码、模型和数据保留各自的许可证。
