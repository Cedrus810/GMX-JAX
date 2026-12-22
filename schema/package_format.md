# AOT 二进制模型包格式草案（未冻结、未实现）

> 状态（2026-12-22）：B1 已在 RTX 2080 Ti 上通过，但下面的 `GMXJXAOT` 格式还没有实现。C1–C3 嵌进 TPR 的是 P0 实验包（magic 为 `GMXPAIR1`、`GMXH2O01` 或 fp32 的 `GMXH2F32`、`GMXMLF32`，布局见 `runtime/src/pjrt_internal.hpp`），通过 KVT 二进制值携带。

## 逻辑区段（对应设计稿 C2）

| 区段 | 载体 | 内容与校验 |
|---|---|---|
| KVT 元数据 | TPR KeyValueTree | schema 版本、backend、整包 SHA-256、模型身份、ML 原子索引摘要、单位、输出能力 |
| 包头 Header | 二进制区首部 | Magic (`GMXJXAOT`)、格式版本、总长度、区段目录表（偏移/长度/SHA-256） |
| 参数区 Weights | 二进制区段 | 参数顺序、dtype、shape、对齐偏移、字节长度、SHA-256；权重在初始化时只上传设备一次 |
| IR 区 StableHLO | 可选二进制区段 | 版本化 StableHLO MLIR、调用约定、custom call 清单（仅用于离线重编译，生产加载器禁用自动编译） |
| 目标表 Targets | 二进制区段 | 平台、已验证设备名、计算能力、PJRT 插件与编译器构建标识、精度、形状、输出变体 |
| 可执行区 Executables | 二进制区段 | 每个目标和变体的 PJRT 序列化可执行字节流与摘要；不匹配时严格拒绝 |
| 自检区 SelfTest | 二进制区段 | 小型探针或同形状测试输入、参考能量/力摘要与浮点容差，用于冷加载自检 |
