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
