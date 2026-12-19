# GROMACS 2027 Adapter (`adapters/gmx2027`)

对应固定测试快照：`v2027-beta`（GitHub 镜像提交 `7fd5363022be3fd010b92d7095a414b75b9ec301`），远端 GROMACS fork 分支为 `feature/nnpot-jax-2027`。

## 职责边界

- 仅本目录允许包含 GROMACS 2027 头文件；与 2026 适配器共用 `runtime/`、`compiler/`、`schema/` 与 `tests/cross_version/`，绝不跨版本传递 C++ 对象。
- 适配 2027 的字典输入输出、可选 virial 回写，以及带缓冲的候选 pairlist（在逐步裁剪前接入设备路径，避免二次加 skin）。
- 注意 2027 筛选使用 `x_A - x_B + shift`，映射至核心约定的 `d_ij = x_j - x_i + image_ij @ box`（`i=A, j=B`）时需翻转 shift 符号并由跨版本测试对拍验证。

## 2027-beta 源码落点清单

- `src/gromacs/applied_forces/nnpot/nnpot.cpp` (L88–217)
- `src/gromacs/applied_forces/nnpot/nnpotoptions.cpp` (L307–374)
- `src/gromacs/applied_forces/nnpot/nnpotforceprovider.cpp` (L153–235, L299–425)
- `src/gromacs/applied_forces/nnpot/torchmodel.cpp` (L324–604)
- `src/gromacs/mdlib/sim_util.cpp` (L1204–1292, L1467–1535)
- `src/gromacs/mdtypes/state_propagator_data_gpu.h`
