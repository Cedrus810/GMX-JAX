# GROMACS 2026.4 Adapter (`adapters/gmx2026`)

对应施工基线：`v2026.4`（GitHub 镜像提交 `6c69f720aa7378fddfee67f99d51aff21ccfb0a2`），远端 GROMACS fork 分支为 `feature/nnpot-jax-2026`。

## 职责边界

- 仅本目录允许包含 GROMACS 2026.4 头文件；所有核心编译、打包、PJRT 运行时调用经由 [gmx_nnpot_aot.h](../../runtime/include/gmx_nnpot_aot.h) 完成。
- 保留 2026.4 原生 `nnpot-model-input1..9`、位置参数与 `TorchModel`（Tensor / tuple 输出）作为默认路径与数值对照。
- 显式启用 `nnpot-backend = jax-aot` 时分派至 `CompileRequest`（`host_version = "gmx2026"`）。
- 单独实现 AOT 路径的每步距离筛选与最小镜像检查，不依赖 2027 源码。

## 2026.4 源码落点清单

- `src/gromacs/applied_forces/nnpot/nnpotoptions.cpp` (L112–293, L365–416)
- `src/gromacs/applied_forces/nnpot/nnpot.cpp` (L178–214)
- `src/gromacs/applied_forces/nnpot/nnpotforceprovider.cpp` (L329–385)
- `src/gromacs/applied_forces/nnpot/torchmodel.cpp` (L409–492)
- `src/gromacs/mdlib/sim_util.cpp` (L1196–1288, L1542–1545)
- `src/gromacs/fileio/tpxio.cpp` (L2995–3051)

## 已实现（C1–C3 主机参考路径，2026-12-21，fork 分支 feature/nnpot-jax-2026）

- `cmake/gmxManageNNPot.cmake`、`src/config.h.cmakein`：GMX_NNPOT_AOT 开关，独立于 Torch。
- `serialization/keyvaluetreeserializer.cpp`、`utility/any.cpp`、`utility/keyvaluetree.cpp`：KVT 二进制值类型 'x'。
- `applied_forces/nnpot/nnpotoptions.{h,cpp}`：新增 mdp 选项，grompp 调用 compiler/aot_compile.py 并嵌包，mdrun 读取包。
- `applied_forces/nnpot/nnpot.cpp`：配对列表范围、通知订阅和 provider 选择。
- `applied_forces/nnpot/nnpotaotprovider.{h,cpp}`：AOT 力提供者，复用 ../common/gmx_bridge.hpp。
- GPU fp32（2026-12-22）：`applied_forces/nnpot/nnpotaotgpuprovider.{h,cpp}`、`mdtypes/ideviceforceprovider.h`（新增），`mdtypes/iforceprovider.{h,cpp}`、`mdlib/sim_util.cpp`、`mdlib/forcerec.cpp`、`mdrun/runner.cpp`、`mdrun/md.cpp`、`mdrunutility/plainpairlistranges.{h,cpp}`、`cmake/gmxManageCuda.cmake`（修改）。
- 规模与电荷修复（2026-12-22）：`nbnxm/{gridset.h,pairsearch.h,nbnxm.h,pairlist.cpp}`、`nbnxm/tests/plainpairlist.cpp`、`topology/{mtop_util.cpp,embedded_system_preprocessing.*}`、`api/legacy/include/gromacs/topology/topology.h`、`mdrun/tpi.cpp`、`nnpotoptions.cpp`。
- 接口整理（2026-12-22）：`nnpotaotpaths.h`（新增，路径默认值）、`src/config.h.cmakein`、`cmake/gmxManageNNPot.cmake`、`mdrunutility/mdmodulesnotifiers.h`、`gmxpreprocess/grompp.cpp`、`mdrun/runner.cpp`。
- MACE 提速与构建修复（2026-12-22）：grompp 统计单原子最多邻居数并写入请求（`nnpotoptions.{h,cpp}`）；关掉 GMX_NNPOT_AOT 时也能链接，自带 Torch 接口的构建可用（`nnpot.cpp`）；能量非有限时的报错说明（`nnpotaotgpuprovider.cpp`）。
