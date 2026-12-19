# P0 运行与复验

在仓库根目录执行 README 中的 experiment.sh。可用 `PJRT_PLUGIN=/绝对路径/插件.so` 指向已信任的插件。默认 CPU 使用 GoMLX 0.117.2，CUDA 12/13 分别使用 jax-cuda12-pjrt 或 jax-cuda13-pjrt 0.12.1。使用调度器时保留原有 CUDA_VISIBLE_DEVICES，未设置时选择 0。脚本不安装驱动，不允许 CUDA 失败后切回 CPU。仅加载可信的插件、模型、IR 和可执行包。

## 默认流程

1. 检查 [MP-small 固定样例](../tests/cross_version/prepared/SHA256SUMS) 的完整性。默认不依赖 Python、JAX、Torch 或完整 GROMACS 源码。模型许可见 [LICENSE-MACE-MP](../tests/cross_version/prepared/LICENSE-MACE-MP)。
2. CMake 编译库、打包器和探针。B1 在独立进程编译 8 元素加法，再在新的工作目录和缓存环境中冷加载。compile_calls 是探针通过 PJRT API 表发起的编译次数，不测量插件内部行为。
3. 对二原子、六原子双体势分别验证 EF 和 EFS，再编译 MP-small 并在独立进程对照 100 帧 Torch 数据。这里的 GMXPAIR1 和 GMXH2O01 都是 P0 实验包，与 schema/package_format.md 中的生产草案独立。只在同一设备型号和同一插件构建上复用包。切换设备后重跑脚本。
4. 通过公开 C ABI 在 2026.4 和 2027-beta 的原版头文件上分别测试两种宿主精度，检查镜像、邻居、原子映射和力累加。可设置 GMX26 与 GMX27 指向完整源码绝对路径。包内 PASS、HOST_PASS、EXPERIMENT_PASS 依次标记原生回放、宿主检查和本次全部选项通过。查看运行目录的 run.log 和 SHA256SUMS。
5. INTEROP=1 额外运行独立 B2。CPU 验证误传 CPU 插件会被拒绝。GPU 测试两个缓冲槽、延迟写入、借用视图、禁止 donation、设备端累加、释放回调和 10000 步结果。当前还有主机同步与读回，不能证明全程零复制。

## 接口与限制

- [公开头文件](../runtime/include/gmx_nnpot_aot.h) 和 [宿主调用示例](../adapters/common/gmx_bridge.hpp)。device_ordinal 为 -1 时用 CPU，0 时用单卡 CUDA。仅接受连续主机 FP64、int32 图和 uint8 掩码，输入与输出内存分离。按包选择 EF 或 EFS。支持一次绑定多次提交，同一模型串行调用。单独的 replay.c 还会检查底层包损坏和错误输入。
- MP-small 仅限 O–H–H、6 条有向边、0.6 nm 截断、固定全周期盒、盒面间距大于 1.2 nm。调用方负责物种和映射。单位为 nm、kJ/mol、kJ/mol/nm、kJ/mol 应变导数。双体势使用 0.4 nm。2026.4 的 IForceProvider 示例仅单独编译，限单 PP rank、无 DD、全 ML 和每步新邻居表。尚未注册进 mdrun。
- 宿主原版单元测试独立运行 `bash adapters/gmx2026/gmx_baseline.sh /path/to/gromacs /path/to/build /path/to/libtorch`，再用 `python3 adapters/gmx2026/compile_provider.py /path/to/build` 编译适配示例。需要 Ninja 和 CPU LibTorch。

## 可选重新转换

- `RECONVERT=1 bash experiment.sh cpu` 需要 CPython 3.14、venv、pip 和网络。转换从固定摘要的原始 MP-small 权重开始，涉及 Torch pickle，只在可信环境使用。可用 MACE_AOT 指向已有带 PASS 的转换目录。compiler/mace/sources/ 含 MACE c7e63b494fc526333bd57035e5be8cb863a3d381 和 mace-jax 39e62d3650635823bb22541d5dbaad02055dee76 的源码与许可。
- `bash run.sh cpu compiler/pair/multi.json` 仅重建自定义双体势，依赖 compiler/pair/requirements.txt。不会运行 MP-small 和固定形状的宿主测试。

## 复验记录

- [桌面仓库 CPU 日志](evidence/desktop-cpu.log) 包含 B1 计数、模型回放、四组宿主检查和 CPU 插件误用检查。历史运行使用了预先下载的 CPU 插件。未设置 PJRT_PLUGIN 时脚本会下载并校验插件。
- [2026.4 原版 CTest](evidence/ctest26.log) 记录上游 Torch 基线。[模型对照数据](../tests/cross_version/prepared/parity.json) 包含单位和逐帧误差。其余文件保留迁移前的数值对照与编译记录。
