# qpsgen 集成契约

工作区中的 `qphase_cam` 使用 qpsgen 的公开接口进行符号动力学计算与精确约化。

## 支持范围

CAM 依赖 `qpsgen>=0.5.1,<0.6`，要求 model schema `2.0`、moment API
`1.0`、reduction API `1.1`。支持的状态布局是
`hermitian-declared-index-v1` 与
`hermitian-normal-anomalous-declared-index-v2`。

## 模型接口

支持符号分岔分析的 CAM 模型实现 `cam_qpsgen_dynamics()`，并返回公开类型
`qpsgen.CovarianceDynamics`。返回对象必须满足：

- 状态坐标采用 QPhase 规范 Hermitian 顺序：对角元、上三角实部、上三角虚部；
- 状态索引连续，参数名称与 `model.params` 完全一致；
- 提供 state matrix，并采用受支持的布局；
- 频率参数声明为 `real`，受约束的物理参数显式声明 qpsgen domain。

模型文件可以使用 `qpsgen.__all__` 导出的名称构造动力学，但不得导入
`qpsgen.covariance`、`qpsgen.numerical` 等内部模块。

## Adapter 边界

solver、postprocessor 与测试统一使用 `QPSGenDynamicsAdapter`，原始
`CovarianceDynamics` 对象为私有实现。Adapter 负责运行时与布局校验、参数顺序、
NumPy 编译函数、精确方向导数、高精度调用、线性约化搜索、符号坐标以及 provenance。

`qphase_cam.core.qpsgen` 以外的代码不得访问 `_dynamics`。约化 plan 与
materialized reduction 可以越过 adapter 边界，因为 `qphase_cam.core.reduction`
需要读取其公开的数学字段。

编译后的数值接口遵守以下 shape：若状态维度为 `n`、参数数目为 `p`、状态矩阵为
`(m,m)`，则 RHS 为 `(...,n)`，Jacobian 为 `(...,n,n)`，参数 Jacobian 为
`(...,n,p)`，状态矩阵为 `(...,m,m)`。

约化搜索结果必须包含 candidates、coverage、truncation reasons 与
`manifest()`；候选可通过 `linear_reduce(candidate=...)` 建立 plan，并支持
fraction-free `materialize()`。每个候选提供稳定、可序列化的 `chart_id`
（`ret:<retained_ids>|eq:<retained_equations>`），用于区分同一 retained 变量的
不同 equation partition，并支持跨 chart 去重与追溯；搜索结果同时携带
`rejected_partitions` 明细（逐条记录被排除 partition 的原因与 retained 坐标），
`manifest()` 中含 `rejected_partition_count` 与
`materialization_skipped_oversized`（消元维数大于 3 的物化跳过）计数。
物化错误属于诊断信息而非 partition 拒绝：`materialization_failures` 按
`chart_id` 逐条记录，`manifest()` 报告 `materialization_failure_count`，
且不计入 `rejected_reason_counts`。
该搜索只覆盖 regular affine-elimination branches；
即使 coverage 为 exhaustive，也不能据此断言 singular branch 不存在。
