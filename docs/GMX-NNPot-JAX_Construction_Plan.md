# GMX NNPot × JAX 施工计划（2026 / 2027 双版本）

2026-12-19 · 设计稿 1.1 · 目标平台 Linux / NVIDIA CUDA · 源码核对已完成，编译、数值和性能实验待执行

## 01　开工决定

**双版本都交付。** 2026.4 是首个开发和生产验收基线，2027 是并列支持目标，当前用固定的预发布快照做接口测试，正式发布后重新核验。两个宿主共用模型导入器、JAX 编译器、模型包格式、原生运行库和物理测试集。任一宿主升级只改自己的适配层。2026 构建、打包、测试均不依赖 2027 源码。

**交付目标**　用户给出受支持的原始模型和常规模拟输入。一次 `gmx grompp` 完成转换、物理校验、针对目标设备的编译和封装。把一份 TPR 拷到干净的计算节点，`gmx mdrun` 通过原生运行库加载，普通步的坐标、图、权重和力留在显存。生产节点不依赖 Python、Torch 或原始模型文件。第一次正式验收只支持一张卡、一个 PP rank、固定原子集合、全体系短程 ML、固定盒 NVE。

**先做两个独立实验。** A 证明模型能按原义转成 JAX，B 证明编译产物能脱离 Python 加载执行。两者都通过，再改 GROMACS。第一张卡建议用 4090，3090 用于异构部署验证。先在目标卡生成 TPR，后续再支持管理节点指派编译作业。

| 优先级 | 工单 | 交付和停止条件 |
|---|---|---|
| P0 | A1 模型保真 | 一个真实 MACE checkpoint 在同一小体系对齐 Torch/JAX 的能量、力和应变导数。失败先查图和权重 |
| P0 | B1 跨进程 AOT | 编译进程退出，纯 C++ 进程冷加载后执行。若触发重新编译，先修部署链 |
| P0 | B2 显存互操作 | CUDA 写入 → PJRT 消费 → CUDA 累加。拿到正确结果、事件证据和拷贝清单 |
| P1 | C1–C3 TPR 与参考路径 | 单个 TPR 可迁移，关闭 Torch 构建也能跑，逐帧与原模型一致 |
| P1 | D1–D3 常驻路径 | 普通步无 ML 引入的坐标、图、力主机往返，重建步单列，能量输出正确 |
| P1 | E1–E2 发布 | 第二种模型架构不改 mdrun，NVE、续跑、兼容性与性能报告齐全 |
| P2 | F 系列 | ML/MM、NPT、多 GPU、自由能逐项开放 |

## 02　上游核查与基线

按[官方发布页](https://manual.gromacs.org/)本次能核验的最新稳定版为 [2026.4](https://manual.gromacs.org/2026.4/reference-manual/special/nnpot.html)，发布时间为 2026-10-02。另有 [2027-beta](https://manual.gromacs.org/documentation/2027-beta/reference-manual/special/nnpot.html) 和开发快照。nightly 中出现下一补丁的条目不能单独证明已发布。以下结论限定在所列 GitHub 镜像提交，开工时记录上游 GitLab 新增差异。

| 快照 | 核验结果 | 在项目中的角色 |
|---|---|---|
| [v2026.4](https://github.com/gromacs/gromacs/tree/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/applied_forces/nnpot) | 位置参数、外部 .pt、LibTorch。已有 pair list 和嵌入处理。[本版修复三斜盒 shift 错误](https://manual.gromacs.org/documentation/2026.4/release-notes/2026/2026.4.html) | **首个施工基线**，保留原始测试输入和既有调用方式 |
| [v2027-beta](https://github.com/gromacs/gromacs/tree/7fd5363022be3fd010b92d7095a414b75b9ec301/src/gromacs/applied_forces/nnpot) | 输入改成字典，支持返回 virial，候选表加缓冲、逐步裁剪。[更新说明](https://manual.gromacs.org/2027-beta/release-notes/2027/major/features.html) | 2027 适配器的固定测试快照，正式版发布后复核 |
| [main 快照](https://github.com/gromacs/gromacs/tree/05a553da8ab70cec2657bb669adbc3927ba42d64/src/gromacs/applied_forces/nnpot) | 实读 nnpot.cpp、nnpotoptions.cpp、nnpotforceprovider.cpp、torchmodel.cpp、mdlib/sim_util.cpp，五文件与 beta 逐字相同 | 仅监测变化，禁止自动合入生产线 |

**兼容性要分开测。** 2027 的输入字典改善了模型调用，仍要求模型符合 LibTorch 导出约定。带旧式输入选项的活动 NNPot TPR 会被明确拒绝。项目记录三个独立状态，即原始权重能否导入、转换后物理量是否相符、特定 GPU 是否能加载执行。没有覆盖率数据前不宣称支持或排斥“大多数模型”。

### 双版本架构与兼容边界

共享核心不包含 GMX 头文件。两个适配器分别以各自的头文件编译，绝不跨版本传递 C++ 对象。建议在独立核心仓库维护以下接口，两个 GMX worktree 固定到同一核心提交。

| 模块 | 责任与数据边界 |
|---|---|
| adapters/gmx2026 | 原生位置参数、Tensor 或 tuple 输出、2026 通知与设备事件、TPR 读写 |
| adapters/gmx2027 | 字典输入输出、可选 virial、带缓冲的候选图、2027 通知与设备事件 |
| compiler | 接受规范化 CompileRequest，完成导入、形状特化、精度选择、编译和参考校验 |
| runtime | 经带版本号和结构体长度的 C ABI 提供 load、bind、enqueue、release。只接收张量描述、设备标识、依赖事件和所有权约定 |
| tests/cross_version | 同一模型、帧集和物理约定在两套宿主中复用。输出差异定位到输入归一化、邻居图、模型执行或力写回 |

**两种模型入口都保留。** 默认路径继续运行各版本原生 Torch 模型。显式启用 AOT 时，导入器按模型族重建计算图，适配器把宿主输入转换为统一张量。对于跨版本使用的旧模型，提供独立的签名转换工具，能确认参数顺序和输出语义时生成桥接描述，无法确定时给出缺失字段。能读懂模型签名不代表其算子已支持 JAX 转换。

**TPR 的兼容层次**　原版普通 TPR 按各自上游规则读取。2026 原生 NNPot TPR 必须能在带 Torch 的修改版 2026 上配合原模型运行。2026 → 2027 的旧 NNPot 迁移提供离线重打包工具，保留模型、拓扑和输入顺序校验。两个版本共用内嵌模型包 schema，各自写宿主 TPR 外壳。目标是同一兼容设备和运行库上复用已验证的编译产物，宿主版本之间不默认承诺整份 TPR 双向通读。

### 2026.4 首轮源码落点

下表固定在提交 6c69f720。先完成这一列的独立闭环。

| 源码 | 核查结果与动作 |
|---|---|
| [nnpotoptions.cpp L112–293](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/applied_forces/nnpot/nnpotoptions.cpp#L112-L293) | 保留 nnpot-model-input1 到 9 的名称、顺序、解析和输出。新增 AOT 选项只在显式选择时生效 |
| [同文件 L365–416](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/applied_forces/nnpot/nnpotoptions.cpp#L365-L416) | 拓扑、KVT 和 checkNNPotModel 分派点。旧路径保留 .pt 验证，AOT 另走 CompileRequest |
| [nnpot.cpp L178–214](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/applied_forces/nnpot/nnpot.cpp#L178-L214) | 直接注册 pairCutoff_。AOT 分支明确区分候选半径和物理截断 |
| [nnpotforceprovider.cpp L329–385](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/applied_forces/nnpot/nnpotforceprovider.cpp#L329-L385) | 缓存 excludedPairlist_，doPairlist_ 控制重建。单独实现 AOT 每步距离筛选与镜像检查，不依赖新版实现 |
| [torchmodel.cpp L409–492](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/applied_forces/nnpot/torchmodel.cpp#L409-L492) | 保留主 rank 推理、Tensor 或 tuple 及求梯度行为作为原始对照。AOT virial 独立写回，不能假设旧模型提供该项 |
| [sim_util.cpp L1196–1288](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/mdlib/sim_util.cpp#L1196-L1288) 和 [L1542–1545](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/mdlib/sim_util.cpp#L1542-L1545) | 力归约、PME 槽、候选通知。按 2026 的事件消费机制绑定设备缓冲 |
| [tpxio.cpp L2995–3051](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/fileio/tpxio.cpp#L2995-L3051) | 核对 version、generation 和仅读拓扑的分支。普通 TPR 保持原写法，扩展包需独立识别并验证原版拒绝行为 |

### 2027 适配器源码落点

下表固定在 2027-beta，仅用于第二套适配器。路径前缀为 `src/gromacs/`，前五项位于 `applied_forces/nnpot/`。

| 入口 | 已有行为 | 施工动作 |
|---|---|---|
| [nnpot.cpp L88–217](https://github.com/gromacs/gromacs/blob/7fd5363022be3fd010b92d7095a414b75b9ec301/src/gromacs/applied_forces/nnpot/nnpot.cpp#L88-L217) | 预处理、模拟初始化、原子重排和 pairlist 通知 | 沿用生命周期，分离参考 provider 和设备调度，防止重复算力 |
| [nnpotoptions.cpp L307–374](https://github.com/gromacs/gromacs/blob/7fd5363022be3fd010b92d7095a414b75b9ec301/src/gromacs/applied_forces/nnpot/nnpotoptions.cpp#L307-L374) | 拓扑处理、KVT 写入索引和 link，末尾调用 checkNNPotModel | 在预处理阶段分派编译，KVT 记版本和索引，保留 legacy 读取规则 |
| [nnpotforceprovider.cpp L153–235](https://github.com/gromacs/gromacs/blob/7fd5363022be3fd010b92d7095a414b75b9ec301/src/gromacs/applied_forces/nnpot/nnpotforceprovider.cpp#L153-L235) | 检查外部模型，主机收集坐标，准备 MM 和 link 输入 | AOT 路径绕开外部文件检查。复用主机路径做正确性对照 |
| [同文件 L299–425](https://github.com/gromacs/gromacs/blob/7fd5363022be3fd010b92d7095a414b75b9ec301/src/gromacs/applied_forces/nnpot/nnpotforceprovider.cpp#L299-L425) | DD 下汇集坐标，从 excludedPairlist_ 筛选 ML 对，按当前盒裁剪。代码留有 DD TODO | 普通非键表会漏 ML–ML 对。先复用排除对和映射，再迁移筛选与裁剪 |
| [torchmodel.cpp L324–604](https://github.com/gromacs/gromacs/blob/7fd5363022be3fd010b92d7095a414b75b9ec301/src/gromacs/applied_forces/nnpot/torchmodel.cpp#L324-L604) | jit::load，from_blob 后送设备，主 rank forward，力、能量及可选 virial 回 CPU，力做归约 | 保留原后端作为基准。仅替换 forward 无法实现整步驻留 |
| [mdlib/sim_util.cpp L1204–1292](https://github.com/gromacs/gromacs/blob/7fd5363022be3fd010b92d7095a414b75b9ec301/src/gromacs/mdlib/sim_util.cpp#L1204-L1292) | GPU 力归约注册及事件依赖 | 评估新增独立 ML 力源，验证同时存在 PME 的情况 |
| [同文件 L1467–1535](https://github.com/gromacs/gromacs/blob/7fd5363022be3fd010b92d7095a414b75b9ec301/src/gromacs/mdlib/sim_util.cpp#L1467-L1535) | 构建 plain pairlist 并发出通知 | 重建步单独计量。普通步只消费驻留候选表 |
| [mdtypes/state_propagator_data_gpu.h](https://github.com/gromacs/gromacs/blob/05a553da8ab70cec2657bb669adbc3927ba42d64/src/gromacs/mdtypes/state_propagator_data_gpu.h) | 暴露设备坐标、力和 ready event | 跟踪坐标读取者计数和缓冲区重分配，禁止缓存失效指针 |

## 03　第一轮施工单

### M0　固定基线与产出目录

在自己的 fork 或本地 worktree 开分支。下面命令针对新克隆，已有仓库可直接从对应提交建 worktree。

```bash
git clone https://github.com/gromacs/gromacs.git gmx-jax
cd gmx-jax
git switch -c feature/nnpot-jax-2026 6c69f720aa7378fddfee67f99d51aff21ccfb0a2
# 独立的 2027 接口测试树，2026 构建无需执行此行
git worktree add -b feature/nnpot-jax-2027 ../gmx-jax-2027 7fd5363022be3fd010b92d7095a414b75b9ec301
git rev-parse HEAD
git diff --stat v2026.4 HEAD -- src/gromacs/applied_forces/nnpot src/gromacs/mdlib/sim_util.cpp
git grep -nE 'checkNNPotModel|plainPairlist|setupLocalGpuForceReduction|forceProviders->calculateForces' -- src/gromacs
git grep -nE 'GMX_TORCH|TorchModel|nnpotforceprovider_stub' -- src/gromacs/applied_forces/nnpot
```

- [ ] 记录编译器、CUDA、驱动、GPU、精度、GROMACS、Torch、MACE、mace-jax、JAX、jaxlib、PJRT 插件版本及构建哈希。把模型、数据集、环境锁文件和测试许可写进 fixtures 清单。
- [ ] 分别用未经修改的 2026.4 和 2027 测试快照跑官方 NNPot 相关测试。保存一份小体系 TorchScript 对照，包括模型调用、图处理和端到端耗时。无法导出的模型用原框架离线对照，标记不可直接比较项。
- [ ] 新建建议目录 `tools/nnpot_aot/`、`src/gromacs/applied_forces/nnpot/aot/`、`tests/nnpot_aot/`、`benchmarks/nnpot_aot/`。编译端和运行端只共享版本化 schema 与测试向量。

### A1　验证真实模型转换

1. 先写有解析力的平滑短程双体势，验证单位、符号、边方向和周期镜像。再选一份自己可分发、单 head、局域且无额外色散或长程修正的 MACE checkpoint。优先试 [ACEsuit/mace-jax](https://github.com/ACEsuit/mace-jax) 已有 Torch 导入逻辑，提取参数和纯函数。其 LAMMPS MLIAP 导出包不能直接充当 GMX 可执行文件。
2. 导入器输出元素表、截断、原子参考能、head、归一化常数、径向基、不可约表示及张量积约定、参数树、模型版本、单位和图方向。逐项核对，不能识别的项在 grompp 报出模块全名与原因。
3. 同一帧做两组实验。先喂同一张显式图给 Torch 与 JAX，定位算子或参数偏差。再分别由原框架和 GMX 建图，对齐排序后的有向边多重集、镜像和输出。保存首个分歧层。
4. 对能量模型用 JAX 对坐标求负梯度。应变变量同时作用于坐标和盒，固定分数坐标及局部镜像整数。对直接预测力的模型独立标记，禁止默认声称保守性及 NVE 适用性。
5. 输出 `model_spec.json`、`weights.bin`、`reference_frames.npz` 和 `parity.json`。真实模型未通过时 B 系列照常用双体势推进。

### B1　验证跨进程 AOT，先于 TPR 格式冻结

- [ ] Python 端用固定形状示例将 E/F 和 E/F/应变导数分别 lower，明确参数顺序、layout、dtype、静态常量、实际保留参数和 custom calls。将导出的可移植 IR 与直接供 PJRT 编译的模块分别做读取测试。[JAX export](https://docs.jax.dev/en/latest/export/export.html) 的完整序列化封装不可直接假设等于 PJRT Program。
- [ ] 原生编译工具和原生加载器锁定同一 [PJRT C API](https://github.com/openxla/xla/blob/main/xla/pjrt/c/pjrt_c_api.h) 插件构建。尝试 Client_Compile → 获取 Executable → Executable_Serialize。结束进程，换工作目录，移走模型、Python 环境和编译缓存，再用 Executable_DeserializeAndLoad → LoadedExecutable_Execute。函数名按锁定头文件复核。
- [ ] 禁止把 [jax.experimental.serialize_executable](https://docs.jax.dev/en/latest/_autosummary/jax.experimental.serialize_executable.serialize.html) 的 Python 配套对象直接定义为 C++ 文件 ABI。逐一探测插件对序列化、视图、布局和事件的真实支持。缺功能时先锁定兼容插件或在同版本 XLA C++ 层做窄桥接，重新跑冷加载测试。
- [ ] 记录导入、编译、序列化、冷加载、首次调用和稳态耗时。严格模式下记录 PJRT 编译调用为零，另查驱动 PTX JIT、运行时 kernel 生成和首次 autotune。未排除这些行为时只声明无 XLA 重编译。
- [ ] 4090 编译 → 4090 冷加载通过。换 3090 必须选中另一个已验证包或明确拒绝，随后在 3090 生成并验证自己的包。暂不承诺无 GPU 主机能编出任意目标。

### B2　验证 GPU 缓冲区所有权

- [ ] 两条 CUDA stream，生产者写已知坐标和步号，运行时读取并输出带步号的测试力，消费者在设备端累加。交替两套输入输出，随机制造延迟，连续跑 10,000 次并检查过期读、提前释放和内存增长。
- [ ] 优先探测 `PJRT_Client_CreateViewOfDeviceBuffer`。借用 GMX 输入必须禁用 donation，明确对齐、跨度、布局和生命周期。输出若取设备指针，持有外部引用，等待输出就绪，直到消费事件完成再释放。指针可见性不代表执行已完成。
- [ ] 若无法安全共享，保留设备端 pack / D2D / scatter 路径。单列字节数和等待时间。若只能主机等待，标为同步原型，不能通过异步验收。严禁把每步 cudaDeviceSynchronize 当成长期修复。
- [ ] 交付 `aot_pack`、`aot_run`、`cuda_interop_test`、一份 Nsight Systems 时间线和插件能力表。先确认全 ML 体系实际能启用 GMX GPU update 和力归约，特别检查经典非键项全部被排除时的调度分支。

## 04　编译与封装

### C1　grompp 接口

以下字段和构建选项均为本项目提案，原版不可直接使用。保留原有 NNPot 开关、输入组和模型路径，默认运行路径不变。

```ini
; 新增选项草案
nnpot-backend          = jax-aot
nnpot-importer         = mace
nnpot-aot-target       = local
nnpot-aot-edge-capacity = 65536
nnpot-aot-policy       = strict
```

容量值仅为示例，按有向边计。由 grompp 汇总拓扑修改后的 ML 原子顺序、元素、PBC、cutoff、所需输出和设备目标。若 KVT 回调拿不到初始坐标、盒或输出策略，增加预处理上下文通知，在最终写 TPR 前完成验证。不要在序列化函数里反复触发编译。

1. 解析配置 → 生成不可变 CompileRequest → 调用独立转换进程 → 核对原模型参考输出 → 编译指定目标和形状 → 冷加载自检 → 原子提交 TPR。失败不得留下看起来有效的产物。
2. Torch 仅在需要它的转换环境存在。新增 `GMX_NNPOT_AOT` 构建开关，拆开现有 GMX_TORCH 对 provider、stub、模型检查和链接的控制。CI 枚举 Torch/AOT 开关四种组合。
3. 对无 GPU 管理节点，第二阶段支持离线指定已验证的编译包，或由 grompp 编排在对应 GPU 节点运行的编译作业，收齐后一次封包。将预编译缓存命中与重新编译分开记录。严格模式缺目标直接失败。

### C2　单文件 TPR

建议先用独立二进制包调通 B1，再把同一字节流嵌入 TPR。独立文件只作开发夹具。生产验收必须能删掉旁路文件。

| 区段 | 必需信息 | 校验 |
|---|---|---|
| KVT 元数据 | schema、backend、包摘要、模型身份、ML 索引摘要、单位、输出能力 | 与拓扑、输入组、运行选项一致 |
| 参数区 | 参数顺序、dtype、shape、偏移、字节长度、内容摘要 | 边界、溢出、布局、权重只上传一次 |
| IR 区 | 可选的版本化 StableHLO 和调用约定、custom call 清单 | 供离线重编译。生产加载器不自动编译 |
| 目标表 | 平台、设备能力、已验证设备、插件与编译器构建、依赖、精度、形状、输出变体 | 按已验证组合选择，单看 SM 不足以保证可用 |
| 可执行区 | 每个目标和变体的序列化字节、索引、摘要 | 禁止不匹配时静默切换 |
| 自检区 | 固定小型探针或同形状测试输入生成规则及参考摘要、容差 | 首次部署检查结果，浮点按容差比较 |

- [ ] 在 `src/gromacs/fileio/tpxio.cpp` 及相关序列化层核查版本、长度、MPI 广播、跳读和工具行为。KVT 只放小元数据。首选版本化、长度前缀的二进制区，避免逐字节转整数、Base64 和无版本文件尾追加。旧读取器必须明确拒绝新格式，关闭 AOT 时保持常规兼容。
- [ ] 测试空包、截断、过大长度、目标缺失、重复区段、损坏权重、拓扑不符、ABI 不符。用 gmx dump 检查摘要，convert-tpr 改动原子集合时拒绝沿用旧包。续跑核对模型与参数摘要，保证相同 Hamiltonian。
- [ ] TPR 含原生可执行内容时按受信任程序分发。摘要只校验完整性。限定插件来源，禁止包内路径任意加载动态库。检查模型许可是否允许随 TPR 分发。

### C3　主机参考路径

使用现有 ForceProvider 输入和主机输出做一次完整模拟。把单位转换、图输入、执行与输出分散写回分别打点。移走原始 checkpoint、禁用 Torch 后重跑。此阶段允许主机往返，作为后续所有设备路径的可执行数值基准。使用同一帧集进行 rerun，避免直接拿已经混沌分离的轨迹逐帧对比。

## 05　设备执行路径

### D1　冻结张量和物理约定

| 张量 | 形状及生命周期 | 约定 |
|---|---|---|
| species、映射、参数树 | N、N、各自固定形状 | 权重及元素顺序常驻，GMX 重排后刷新局部映射 |
| x、box | [N,3]、[3,3] | 行向量，nm，明确实际步长和内存跨度 |
| src、dst、image、mask | [C]、[C]、[C,3]、[C] | int32 索引、整数镜像和有效位。C 为有向边容量 |
| E、F、应变导数 | 标量、[N,3]、[3,3] | kJ/mol、kJ/mol/nm、kJ/mol，提交前转换为 GMX virial 约定 |
| status | 设备标志和计数器 | 记录有效边数、溢出、数值错误和图版本 |

定义 i 接收 j 的消息，位移为 `d_ij = x_j - x_i + image_ij @ box`。2027 筛选使用 `x_A - x_B + shift`，取 i=A、j=B 时应翻转该 shift 才得到同向约定。2026 从实际 pair 和 shift 通过跨盒双体参考帧单独确定方向。反向边同时交换索引并翻转镜像。先查输入图是否已双向，避免重复扩边。每个适配器明确自环、重复镜像、截断等号和有向计数规则。

以原模型使用 Å 和 eV 为例，坐标乘 10，能量乘约 96.48533，力乘约 964.8533。优先在 JAX 内把 nm 输入映射成以 kJ/mol 表示的标量能量再对 nm 求导，避免二次换算。应变导数经独立的符号、转置与系数测试后交给 GMX，不能把原框架 stress 原样写入。用体积变化、单轴和剪切有限差分同时验证，再与 [GMX virial 定义](https://manual.gromacs.org/documentation/2027-beta/reference-manual/details.html) 和经典双体解析算例核对。

### D2　邻居图

- [ ] 2026 先用 nstlist=1 独立跑通，再注册物理截断加 skin 的候选半径，验证实际搜索范围足够，逐步按物理截断筛选。2027 复用其带缓冲的候选来源，在逐步裁剪之前接入设备路径，避免二次加 skin。两版均从 excludedPairlist_ 取候选并核对映射，重建时上传候选。区分含 skin 的候选容量和裁剪后的有向边容量。普通步在 GPU 用当前坐标及盒更新位移、按模型 cutoff 裁剪并压紧。重建步仍有主机参与时标为部分驻留。
- [ ] 先用 nstlist=1 做基准，然后测 5、10、20。对穿越边界、高速接近、三斜盒和刚好跨 cutoff 的帧，用独立枚举镜像的暴力图逐帧比对。统计缓冲不是严格上界。若需要严格保证，增加相对重建时的最大位移检测，触及半 skin 前重建或停步，变盒另计形变。
- [ ] 第一版限最小镜像唯一的盒。对多镜像、小盒和非支持 PBC 显式拒绝。padding 采用合法索引和安全非零占位向量，在距离倒数、球谐、归一化、聚合之前处理无效边。零邻居和全部 padding 时能量及梯度必须有限。
- [ ] 优先在重建时按候选展开后的上界选择已编译容量，确保普通步不可能越界。首版单容量不足时在积分前终止并打印所需容量，禁止截断。多桶版只可切换预编译变体。若改用设备端动态建图，溢出必须阻止错误力被积分器消费。
- [ ] 第二版把候选构建迁移到设备。先比较复用现有空间分箱与独立 GPU cell list 的重建成本和边集正确性，再决定是否共享。全 ML 场景单列 GMX 经典非键搜索的空工作量。

### D3　调度与力合并

1. 初始化时载入匹配可执行体和权重，统计 GMX、PJRT 内存池、参数、候选、激活和临时工作区的峰值。限制内存池争用，记录首次与稳态分配。
2. GMX 坐标 ready → 设备端 gather、单位转换及图裁剪 → PJRT 执行 → 输出 ready → 按映射 scatter 到独立的 ML 力缓冲区 → GMX 合力 → update。不要让 PJRT 和 GMX 同时写最终力数组。
3. 检查 `setupLocalGpuForceReduction` 和 `execute()` 之间现有力源槽、事件消费计数、清零和累加约定。若 RVec 槽已被 PME 占用，增加独立输入或串行设备加法。全 ML 若未走 NBNXM reduction，单独建立 ML → update 依赖。重建和重新分配后重新绑定。
4. 将设备路径排除在原 CPU provider 调用之外。验证无 ML、仅 ML、ML 加已知外力三种情况。每步只提交一次 ML 力，CPU 参考路径只能显式选择。
5. 根据实际能量、压力、耦合与日志请求读取必要的标量或 3×3 张量。普通步只需要力时先运行同一 E/F 图并将 E 留在设备，再按收益决定是否另编 F-only。不能由 nstenergy 单独推断所需物理量。
6. CUDA Graph capture 放在正确性与依赖验证之后。若插件不能 capture，先使用正常异步 launch，单独报告主机提交开销。

**驻留验收分级**

| 步型 | 首版要求 | 证据 |
|---|---|---|
| 普通步 | ML 新增的坐标、边、力 H2D/D2H 均为 0，无全设备同步，无重新编译 | 按 NVTX 区间统计 CUDA API、memcpy、事件等待 |
| 邻居重建步 | 第一版允许一次候选上传，记录方向、字节和频率。完整驻留版要求消除该上传 | 对比 nstlist 和边数缩放 |
| 观测、耦合及输出步 | 仅取必要结果，轨迹、检查点等 GMX 自有传输单列 | 与相同输出配置的 GMX 基线比较 |
| 全部步 | 记录 D2D、布局转换、隐式等待及内存峰值 | 只有无额外设备复制的通路才标记零拷贝 |

## 06　验证、推广与合并

### E1　测试矩阵

以下是起始验收目标，未经实测。先用高精度参考标定模型本身的噪声，预先登记精度与阈值。修改阈值需附失败样例和原因。

| 测试 | 建议执行与判定 |
|---|---|
| 同图数值 | 至少 100 帧，含随机扰动和边界。FP32 初始目标为能量绝对误差 P99 ≤ 0.01 kJ/mol/atom，力相对 L2 ≤ 1e-3。近零力单列绝对 RMSE 和最大分量误差 |
| 梯度与对称性 | FP64 双体势中心差分扫步长，非零方向相对误差目标 1e-6。真实模型另测平移、同元素置换、同时旋转盒和坐标、周期换像。比较旋转后的力 |
| 图和索引 | 对边多重集、整数镜像、mask、重排逆映射要求精确一致。容量 C−1、C、C+1 均有测试。故意制造 NaN 和溢出 |
| virial | 体积、单轴和剪切应变，检查所有分量，包含跨盒相互作用。检查能量导数、GMX 压力与回写三处，未通过禁止 NPT |
| 积分 | 固定初态、无恒温器，至少三组速度种子，每组 10 万步，再做半步长等物理时长对照。报告能漂斜率、区块不确定度与参考路径差值，显著额外漂移阻断发布 |
| 续跑 | 连跑和中途写 checkpoint 重启，核对恢复首步 E/F、图重建、累计步数和长期统计。跨 GPU 不强求逐位相同 |
| 打包 | 空缓存、无 Python、无原始模型、无网络，单 TPR 启动。错误目标、破损包、缺插件、过旧 ABI 必须在积分前失败 |
| 回归 | AOT 关闭时原测试通过，原 Torch 路径可用。输入不支持时输出原因，禁止静默删除势能项 |

### E2　兼容性与性能验收

**最小支持矩阵**　第一份真实 MACE 权重过关后，换另一份同架构权重检查是否写死元素、head 或 cutoff。第二个模型族建议先做局域 ANI 类描述符，强制验证角三元组容量和元素通道。通过新增前端、PBC 适配与编译图接入，原则上不改 mdrun。若需要改动公共 ABI，记录具体缺失语义。NequIP / Allegro、带电或长程模型按需求再排。每个模型条目记录版本、权重摘要、可用输出、PBC、精度、GPU 和失败原因。

**基准对照**　同一 GPU、模型、体系、精度、时间步、邻居表策略和输出频率。A 为上游 Torch，B 为 JAX AOT 主机参考，C 为 AOT 设备路径，D 为独立 JAX 推理。D 仅用于分解开销。分别测约 256、2,048 和 8,192 原子，显存不足时记录上限。每项预热 1,000 步，测量 10,000 步 × 3 次，另报冷启动。

- 记录 ns/day、ms/step、中位数和 P95、重建步成本、模型/图/归约时间、GPU 峰值显存、D2D/H2D/D2H 字节、CPU 等待、TPR 大小和编译时间。
- 吞吐用无 profiler 运行采集，另取短时间线归因。标注是否启用 GPU update、CPU fallback、CUDA Graph、TF32。禁止用不同势能模型算加速比。
- 若参考每步时间为 t_ref，新路径为 t_new，一次性额外成本为 ΔT，且 t_ref > t_new，则回本步数为 ceil(ΔT / (t_ref − t_new))。若分母非正，直报当前无吞吐收益。

### E3　双版本合并门槛

- [ ] 两套构建分别跑 Torch 与 AOT 的四种开关组合。普通 MDP 不写新字段，修改版输出的普通 TPR 用对应原版 mdrun 做回读测试。
- [ ] 2026 的原始位置参数模型、无显式力的能量模型、带力 tuple 模型各保留一例。2027 的字典模型覆盖有无 virial。原版不支持的组合独立标记。
- [ ] 对同一受支持的真实 checkpoint，两个 grompp 各产出自包含 TPR。对拍元素编号、边多重集、E/F、应变导数、整步合力和续跑首帧。两套运行库均通过冷启动、显存驻留与断网执行。
- [ ] 2026 和 2027 同时交付测试报告。后续补丁先在独立 CI 任务试编译，验证后才加入兼容清单。跟踪 main 的失败只生成适配差异报告。
- [ ] 迁移工具从旧输入和原始权重重建目标宿主 TPR，只有模型包、形状、设备和 ABI 均匹配时才直接复用其中的 executable。降级时遇到目标不支持的物理项须拒绝。

### F　扩展顺序

1. **机械嵌入 ML/MM**。按拓扑逐项列 ML–ML、ML–MM、MM–MM、1–4、跨界键、约束、link 和 PME 修正的唯一贡献者。用解析体系验证无漏算和双算。
2. **NPT 与电静嵌入**。分别验收变盒候选更新、应变导数、MM 反作用力、link 力投影及总动量。长程和自洽电荷单独定义能力。
3. **多 GPU**。对局域消息传递比较扩大 halo 后只算 owned 原子能量并反向归还 ghost 力，及逐层特征交换与反向通信。用跨分区分子和 1/2/4 rank 对照验证能量唯一计数、边界力和通信量。
4. **自由能和高阶导数**。把 λ 作为运行时标量，增加 dU/dλ 或 HVP 变体，先用有限差分校验。暂缓引入通用 HamiltonianIR 和整段 MD 反传。

## 07　建议提交顺序与排期

单人全职粗估，假定可使用目标 GPU、已有可复用的权重转换器。每个工单以测试产物为完成条件。插件缺能力、模型算子缺失以及调度重构另计。

| 提交 | 预计工作日 | 应随提交附带 |
|---|---:|---|
| 01 基线和夹具 | 1–2 | 固定提交、执行环境、原版输出、解析势 |
| 02 A1 模型转换 | 2–5 | Torch/JAX 双阶段 parity、失败样例 |
| 03 B1/B2 原生运行时 | 3–7 | 跨进程冷加载、事件压力测试、拷贝报告 |
| 04 C1–C3 单文件闭环 | 4–8 | grompp 编译、TPR 往返、无 Torch 主机参考 |
| 05 D1/D2 设备邻居图 | 3–6 | 正交与三斜盒、溢出、重排、重建测试 |
| 06 D3 合力与 update | 5–10 | 无重复力、设备时间线、全 ML 调度证据 |
| 07 E1/E2 验收与第二模型 | 5–10 | 兼容矩阵、NVE 与续跑、3090/4090 报告 |
| 08 2027 适配与跨版本验证 | 5–12 | 第二宿主、双版本 CI、迁移和数值对拍 |

**2026 首个单文件版本预计 10–22 个工作日，2026 首轮验收预计 23–48 个工作日。双版本合计暂估 28–60 个工作日。** 估算不含 F 系列、未来上游破坏性变更和任意旧模型自动转换。若第 03 项仍依赖 Python 反序列化或加载时重新编译，保持原生实验独立，暂缓冻结 TPR 格式。

**第一天交付物**　固定 2026.4 基线，跑通原版 NNPot 测试，保存一帧三斜盒跨边界双体势的解析 E/F/应变导数，完成一个独立编译、独立加载的最小测试。下一次决策只看两件事，冷加载是否真正跳过编译，以及运行库能否安全消费外部 GPU 缓冲区。


## 08　长期设计目标

- 一个模型注册表覆盖 MACE、ANI、NequIP、Allegro 与带电模型。模型适配器声明物理能力，宿主只负责数据和调度。
- 一次 grompp 编排多种 GPU 目标，管理节点可复用已有编译缓存。每份宿主 TPR 携带所需的目标变体，计算节点不安装 Python。
- 同一模型包支持 E/F、virial、λ 导数和 HVP 等按需编译的入口。按用途选择图，避免普通 MD 承担高阶导数开销。
- 保持核心可独立部署，将来接入 OpenMM 或其他宿主时，沿用编译、数值验证与显存互操作测试。
