# AOT 二进制模型包格式草案（冻结于 B1 通过后）

> 注意：按施工计划，在 B1（跨进程 `Executable_Serialize` → `Executable_DeserializeAndLoad`）于真实 GPU 插件上验证通过前，本格式保持草案状态，不写入 GROMACS TPR 生产代码。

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
