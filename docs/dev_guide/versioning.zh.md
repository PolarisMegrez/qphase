---
description: QPhase 2.0 公开接口、数据兼容性与工作流迁移
---

# QPhase 2.0 兼容性与迁移

## 公开接口

复现 1.x 结果时，请保留原版本和运行环境。QPhase 2.0 不提供 1.x 迁移命令。
读取归档前请单独核对清单中的格式标识，包版本号与格式编号彼此独立。加载归档会保留源文件原样。

公开发行包为 `qphase`、`qphase-sde` 和 `qphase-viz`。CAM 仅在工作区提供。
仓库的 `models/` 目录单独提供项目插件。复现实验还需保留匹配的模型、工作流、输入数据、插件版本和数值环境。

| 使用者 | 2.x 支持范围 |
|---|---|
| 研究人员 | 文档列出的 CLI 命令和选项、`qphase.workflow/2` 作业和输入声明、SDE 与 Viz 公开配置、下述产品与归档操作 |
| Python 应用开发者 | 文档列出的项目发现入口、`qphase.core.workflow.load_workflow`、`SchedulerService` 的规划执行接口、`Scheduler.run` 的公开参数及结果语义 |
| 插件作者 | [插件协议](protocols.md)、[资源声明](resource_packages.md)、公开配置 schema，以及 `qphase` 入口组下的 `engine.*`、`backend.*`、`analyser.*`、`visualizer.*` 等命名空间 |

队列内部记录、已编译请求的序列化结构、规划对象、缓存布局和内核实现可以调整。
请编辑 Workflow 声明后重新编译，或通过服务修订允许修改的待执行作业。
编译时会保留声明快照，之后对原始文档的改动不会更新已提交的任务。
本地 GUI 所在进程可能加载项目插件代码，请仅打开可信项目。

通过 `qphase.data.load_products`、`load_bundle`、`save_products` 和文档中的 Dataset、Artifact 契约读写科研结果。
原样复制已恢复的结果包会保留其 ID。另存选取的扫描点会产生新身份，并记录已发布的直接来源。
若引用指向的归档已被替换，请重新打开原副本，或取得新结果的引用。
派生选择涉及私有描述符改写时，需要使用能够处理该描述符的适配器。

需要对齐的产品应为参数坐标和底层变量声明一致的单位。已知无量纲可写 `1`。
先显式换算单位，再比较网格。缩小样本集合时，应基于新集合重新计算依赖它的不确定度。
轨迹图要求有物理时间坐标，且所选变量自身声明场振幅语义。
SDE 的 `State` 和 `TrajectorySet` 供底层开发使用。长期归档使用 Artifact 接口。

## 流式执行与检查点迁移

- 原 `save_stride` 对分析网格的作用移至 `analysis_stride`。移除 `keep_traj`，
  用 `trajectory_output: null` 关闭轨迹发布，或用 `trajectory_output: {stride: 8}` 每八个积分步发布一次。
  如需让输出与分析共用同一采样间隔，请显式设置两个步幅。
- 移除 `stream_analysis`。按消费者能力选取 `time_streaming` 的 `"off"`、`"auto"` 或 `"required"`。
  可直接使用 SDE 注册的 `multitime_observable` 和 `trajectory_statistics` 分析器。
- 工作区估计使用 `AnalyserWorkspaceRequest.n_channels` 表示解析后输入的通道数，
  替代 `n_record_modes`。计划读取工具改用等间隔的 `snapshot_grid`，替代 `snapshot_boundaries`。
- 已发布结果可独立于检查点读取。恢复计算要求插件版本一致，并通过数值身份和协议校验。
  旧 `chunk-N.pkl` 检查点请保留原环境。CuPy 支持批次重放，精确时间快照要求 NumPy 和支持恢复的消费者及观察器。
  详见 [SDE 引擎](../api/qphase_sde/engine.md)。

## 迁移 PSD 与 Allan 测量配置

升级 SDE 工作流时，请同时更新测量配置和输入绑定。分析器会拒绝已移除的配置键。
读取产品元数据的程序还需更新生产者属性名并核对变量单位。

1. **PSD/Allan `measurement` union。** `PsdAnalyserConfig` 与 `AllanVarianceConfig`
   删除了顶层 `kind`/`modes` 键，改为严格判别的 `measurement` union。PSD 取
   `measurement: {complex_field: {channels, representation, orientation?}}` 或
   `measurement: {sampled_scalar: {channels, ...}}`；Allan 取
   `measurement: {phase_frequency: {channels, orientation, amplitude_floor, min_independent_windows}}`
   或 `measurement: {sampled_scalar: {channels, min_nonoverlap_pairs}}`。相位路径的全部旋钮
   （`orientation`、`amplitude_floor`、`min_independent_windows`）移入 `phase_frequency`
   变体；`sampled_scalar` 变体为 `extra="forbid"`，不接受 `orientation`。

   ```yaml
   # 迁移前
   analyser:
     psd: {modes: [0], kind: complex, orientation: phase_decreasing}
     allan_variance: {modes: [0], min_independent_windows: 4}

   # 迁移后
   analyser:
     psd:
       measurement:
         complex_field:
           channels: [0]
           representation: complex
           orientation: phase_decreasing
     allan_variance:
       measurement:
         phase_frequency:
           channels: [0]
           min_independent_windows: 4
   input_bindings:
     psd: {signal: input.trajectories}
     allan_variance: {signal: input.trajectories}
   ```

2. **requirement 由 `trajectories` 更名为 `signal`。** 两个分析器的 typed 输入
   requirement 现名为 `signal`，workflow 必须显式绑定：
   `input_bindings: {<analyser_label>: {signal: input.trajectories}}`。
3. **`source_analyser` 更名为 `producer_analyser`。** `assemble_typed_product`
   写出的 typed product 属性（及 provenance 条目）全局使用新键；读取
   `attributes["source_analyser"]` 的消费方必须改用 `producer_analyser`。
4. **typed product 携带逐变量 units。** `assemble_typed_product` 新增 `variable_units`
   参数，spectral analyser 在 product 边界为所有数值叶标注 units。sampled-scalar PSD
   的 `psd`、`psd_std`、`psd_sem` 均带有 `<value-units>^2/inverse_time` 形式 units
   （源 observable 无量纲时为 `1/inverse_time`）；sampled-scalar Allan 的方差、SEM
   与逐轨迹叶带有 `<value-units>^2`（无量纲为 `1`）。phase 路径的方差叶声明
   `inverse_time^2`，mean-frequency 叶声明 `inverse_time`。源 units 为 `"1"` 或 `""`
   时统一归一为上述无量纲形式。PSD product 以顶层属性暴露 `convention`，复场 product
   另暴露 `representation`。
5. **`kind: modular` 已移除。** 复场模长的 PSD 改写为 `measurement.complex_field`
   内的 `representation: magnitude`。
