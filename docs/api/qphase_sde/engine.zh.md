---
layout: default
title: 引擎
parent: qphase_sde
grand_parent: API 参考
nav_order: 1
---

# SDE 引擎

SDE 引擎（`qphase_sde.engine.Engine`）负责协调积分循环、数据存储与可选的逐步分析。

## `EngineConfig`

在任务配置中，这些键位于 `engine.sde` 下：

| 键 | 类型 | 说明 |
| :-- | :-- | :-- |
| `dt` | `float` | 积分步长，必须足够小以保证稳定。 |
| `t0` | `float` | 观测开始时刻。引擎从物理时间零开始积分，并丢弃预热区间 `[0, t0)`。 |
| `t1` | `float` | 积分和观测的结束时刻。 |
| `n_traj` | `int` | 系综轨迹数。 |
| `seed` | `int \| None` | 随机种子，用于可复现。 |
| `ic` | `Any \| None` | 初始条件。 |
| `analysis_stride` | `int` | 根分析信号每 `N` 个积分步保存一次，不控制轨迹输出。 |
| `trajectory_output` | `{stride: int, modes: list[int]} \| None` | 发布的轨迹产品；`null` 表示不输出轨迹。 |
| `time_streaming` | `"off" \| "auto" \| "required"` | 时间流式策略；YAML 中必须加引号。 |
| `record_modes` | `list[int] \| None` | 要记录的物理模式；`None` 表示全部模式。 |
| `checkpoint` | `{level: "off" \| "batch" \| "time", time_interval_steps: int \| None}` | 恢复等级与时间快照间隔（单位为积分步）；见下文「检查点与恢复」。 |

`keep_traj` 与 `save_stride` 已移除：schema 会拒绝它们并给出新写法。轨迹输出是否
存在及其间隔只由 `trajectory_output` 决定。

## 预热与观测窗口

高层 engine 总是在物理时间零初始化模型。从 `0` 到 `t0` 的状态会正常积分但不保存，
从 `t0` 到 `t1` 才采集数据。固定步长下两个边界都必须是 `dt` 的整数倍；含显式时间
依赖的模型在预热期间仍会收到正确的物理时间。

预热会增加计算量，但不增加保存轨迹所需内存。非零 `t0` 可排除初态向稳态弛豫对 PSD
和时间域统计的污染，但不会消除稳态下持续存在的软模涨落。

## `analysis_stride` 与内存控制

`analysis_stride` 允许积分器使用保证稳定的小 `dt`，但只分析（并用于 FFT）每 `N` 个样本。分析信号的有效采样间隔为 `dt * analysis_stride`，这会收窄 PSD 的 Nyquist 频率，但**不改变**真正的频率分辨率：

```text
df = 1 / (t1 - t0)                                # 频率分辨率（不变）
f_Nyquist = pi / (dt * analysis_stride)           # Nyquist 频率（降低）
```

记录信号的粗略内存估算：

```text
内存 ~ n_traj * ((t1 - t0) / (dt * analysis_stride)) * n_modes * 单个元素字节数
```

轨迹输出单独配置。`trajectory_output: null` 不发布 `trajectories` 产品；
`{stride: N, modes: [...]}` 保存所选物理模式的每 `N` 个积分步。两套采样网格相互
独立：一次积分调用返回两套网格的并集，各自保留自己的列选择，因此 `stride` 不需要
是 `analysis_stride` 的整数倍：

```yaml
engine:
  sde:
    analysis_stride: 1
    record_modes: [0, 1, 2]
    trajectory_output: {stride: 32, modes: [1]}
```

`record_modes` 只减少保存的数据，不改变实际参与积分的状态。轨迹通过
`meta.mode_indices` 保存物理模式映射，analyser 配置仍使用物理模式编号：

```yaml
engine:
  sde:
    record_modes: [0]
analyser:
  psd:
    modes: [0]
```

轨迹数组沿用状态 dtype，因此 `complex64` CuPy 仿真不会在保存时被提升为
`complex128`。

对于窄的低频峰，选择 `analysis_stride` 时应使 `f_Nyquist` 远高于感兴趣的最高频率，以避免混叠。例如 `dt=0.1`、峰位在 `0.1` rad/s 附近时，`analysis_stride=50` 给出 `f_Nyquist ~ 0.63` rad/s，已经足够。

```yaml
engine:
  sde:
    t0: 0.0
    t1: 10000.0
    dt: 0.1
    analysis_stride: 50
    trajectory_output: null
    n_traj: 100
```

## `time_streaming`

| 取值 | 行为 |
| :-- | :-- |
| `"off"` | 走物化参照路径。 |
| `"auto"` | 优先流式计划；不适用且预算允许时回退，并在执行计划中记录原因。 |
| `"required"` | 只接受时间有界的内存计划。 |

PyYAML 会把裸写的 `off` 解析为布尔 `False`，因此枚举会拒绝布尔值并提示写成
`time_streaming: "off"`。执行计划记录请求的策略、解析出的策略以及每一条阻断原因
（`time_streaming_requested`、`time_streaming_resolved`、`streaming_blockers`，
以及完整的 `time_plan` 与 `budget` 段）。若不存在时间有界的计划，`required`
会在规划期、任何分配之前失败。解析为流式策略的计划走时间分块运行时：每个轨迹
批次逐块推进，把每一块的样本交给分析器图里的时间消费者，因此不分配整段记录
缓冲。块内变换链由这一循环执行：一个变换每块只调用一次（无论有多少后继读取它
的输出），它的前瞻持有样本会在后继 finalize 之前送达后继。本版仍未接线的图会被
以定位明确的错误拒绝，而不是回退到物化路径：需要在推进过程中**发布**的产品（轨迹
记录，或块内变换的输出）需要增量 writer，而没有后继读取的块内变换会被静默丢弃。
物化参照路径永远不会被拒绝。

**早停时调度器保证什么。** 消费者只会按顺序、连续地收到循环真的产出过的区间；
早停把上游交付的**前缀**交给下游节点，调度器检查的正是「该前缀确实由前驱交付」
以及「不超过计划传播的长度」。它**不**核对这份前缀对某个变换的声明是否*完整*：
第三方块内变换在批次提前结束前是否交出它 `max_lookahead_samples` /
`anchor_lag_samples` 承诺的每一个锚点，属于该变换自己的契约。内置变换
（`multitime_observable`、`observable_transform`）实现了这一点并由
`tests/qphase_sde/runtime/test_early_stop_anchors.py` 覆盖；依赖最终记录长度的
归约则直接拒绝早停，不会按截断记录分段。

### 能力表、限制与内存量纲

| 消费者或功能 | 时间流式 | 不可用时的行为 |
| :-- | :-- | :-- |
| `moment_statistics`、`trajectory_statistics`、`quadratic_moments`、`coherence_matrix`、`coherence_carrier`、`multitime_observable`、`observable_transform` | 支持 | 可逐块规划与执行，包括单扫描点、单轨迹批次。 |
| `psd`、`allan_variance`、`trajectory_diagnostics` 以及需要完整时间轴（含原始场输入）的其他分析器 | 不支持 | 给出定位明确的 `no_time_streaming` / `materialized_time_axis` 阻断；`required` 在规划期失败，`auto` 对整图回退。 |
| 推进过程中发布 `trajectories` 或块内变换输出 | V1 拒绝 | `missing_incremental_writer`：内置 `npz/3` 声明 `incremental_write = false`。保持 `trajectory_output: null`，只发布有界统计。 |
| observer | 仅当声明有界状态与载荷（`FirstPassageObserver`） | `unbounded_observer_state` 阻断 `required`；可能提前停止批次的 observer 会阻断依赖分段的归约（`unknown_length_with_early_stop`）。 |
| 自适应步长 | 拒绝 | `adaptive_stepping`；V1 不会静默改成固定网格。 |
| `mode: analyze` | `required` 拒绝 | 上游记录已存在，V1 没有对文件输入的时间分块路径。 |

两套内存量纲分开报告、绝不相加：设物理轨迹批次 `B`、块容量 `U`、已记录复模式数
`D`、完整有效样本数 `N`、全状态样本数 `S`，流式工作集为 `O(B · U · D)`（另加
`O(B · chunk_steps · noise_dim)` 噪声、`O(B · A)` 块内通道与声明的跨块消费者状态），
与 `N` 无关；物化参照路径为 `O(B · N · D)`。计划同时给出
`budget.bounded_working_bytes` 与 `budget.materialized_record_bytes`，并标明
`estimated = true`：它们是规划估算，不是运行期实测峰值。规划与流式执行都不会构造
长度 `O(N)` 的向量、坐标数组或 Python 列表。

精确 RNG 状态恢复与批次重放是两种不同契约。NumPy 报告
`recoverability = exact`：`checkpoint.level: time` 可导出并恢复完整生成器位置，
重启后从安全积分边界续算。CuPy 报告 `replay_only`：没有可移植的任意时刻 RNG 状态，
因此规划期拒绝 `time`，`batch` 是其支持的长任务恢复方式——重启后从已提交边界用同一
随机流重放被中断的轨迹批次。两种契约在科学配置或执行布局改变时都会拒绝，而不会
悄悄重新播种。

## 检查点与恢复

`engine.sde.checkpoint` 只说明这个作业**要求**什么恢复等级；是否真的写检查点、
保留多少代、成功后是否清理，仍由共用的 `system.scan_runtime.checkpoint` 决定
（`enabled`、`keep_on_success`、`retain_generations`、`interval_chunks`）。请求了
非 `off` 的等级而共用服务未启用时，规划期直接拒绝，不会静默地整段重算。

| 等级 | 提交点 | 说明 |
| :-- | :-- | :-- |
| `off` | 无 | 不写检查点；失败后从头重算。 |
| `batch` | 完成一个轨迹批次的扫描片、并已并入归约器之后 | 工作单元由 SDE 定义。失败后从该批次边界**重放**同一段随机流，因此不需要导出 RNG 状态；这是长任务在无法导出 GPU RNG 时的默认恢复方式。 |
| `time` | 同一批内的安全积分边界，且所有消费者已处理完该边界 | 另含物理步、状态、全部 RNG 状态、observer 状态、两套采样游标、每个节点每个扫描点的消费者状态与其有界历史。能力门：后端必须能导出精确 RNG 状态（NumPy），每个时间相位消费者必须声明 `supports_restore`，每个 observer 必须声明 `exact_state`。CuPy 报告 `replay_only`，显式请求 `time` 时在规划期被拒绝并说明只能批次重放。 |

`time_interval_steps` 以**积分步**为单位（不是进度刷新间隔）。计划里的
`checkpoint_plan` 用常数大小的等差网格 `snapshot_grid`（首边界、步长、数量、末边界）
描述向上对齐的安全边界——不会展开成逐块列表，因此规划内存不随记录长度增长——并给出
重启后最多需要重做的步数 `max_redo_steps`（请求间隔 `I`、最大块长 `C` 时为
`min(N, I + C - 1)`）；observer 检查与范数守卫只会把块变短，因此快照只会提前、
不会越过声明的界。

一份快照包含：协议与算法版本、规范化科学配置与其指纹、图/插件/模型内核指纹
（含插件源文件 SHA-256，未提交的项目插件不只记 git 版本号）、dtype、时间网格、
RNG 算法与逻辑分组、后端限制、执行布局（tile/batch/chunk 几何）、已完成区间与
下一工作单元、已完成扫描片的 compact products 引用（同一存储里的内容寻址键，
加载时校验存在性、数组形状与区间不重叠）、未完成扫描片的轨迹归约器状态。恢复时
重建导出索引、临时缓冲与编译对象，不持久化设备指针、闭包或 stream；区间重叠、
数量不符、标签或形状不一致、科学配置或执行布局改变都会被拒绝（V1 保守拒绝改变
tile/batch/chunk 几何的恢复）。允许改变的只有不进入科学指纹的设置：`system.reporting`、
`system.logging`、`system.scan_runtime.checkpoint`、存储布局设置以及 `save`/`tags` 之类的装饰性字段。

```yaml
engine:
  sde:
    time_streaming: required
    trajectory_output: null
    checkpoint:
      level: time
      time_interval_steps: 500
```

## `mode: analyze`

设置 `engine.sde.mode: analyze` 后，引擎不会对上游输入执行新的仿真，而是直接
运行配置的分析器。这常用于下游后处理，例如对逻辑 scan dataset 的 PSD 做
Lorentz 拟合：

```yaml
- name: fit
  input:
    from: sim
    mode: dataset
  engine:
    sde:
      mode: analyze
  analyser:
    lorentz_fitter:
      scan_param: epsilon
      mode: 0
```

编译器会把 analyser `ProductGraph` 冻结到 compiled job。运行时，每个 analyser 直接消费
命名 `Dataset` 输入并返回其声明的 typed products；engine 不会在节点之间重建
非类型化结果容器。trajectory batching 只对直接消费 trajectory 的图前沿
producer 使用 typed reducer，并按 scan 点维护独立状态；全部批次完成后，归约产品重新进入
冻结的 ProductGraph，下游节点只执行一次。积分阶段仍保持 scan tile 融合，dense tile 产品由
core 的 schema 驱动组合函数拼接。observer payload 同样按 scan 点归约，并可通过
`point_view()` 选择。

typed analyser 的 `execute()` 契约会显式接收 scheduler execution context。
内置逐点 analyser 在 scan 点之间检查取消；其他 analyser 也可通过同一 context 报告领域进度并
响应取消，而无需把运行时服务混入科学 metadata。

## `SDEDataBundle`

`engine.run()` 的每个返回路径都返回 `SDEDataBundle`：一组命名 typed data
products 加上 job 级 provenance。调度器通过 `qphase.data` 将其持久化为 job
目录内的 Artifact v4 目录：

*   `artifact_manifest.json` — 经过完整校验的 manifest（`qphase.artifact/4`）：
    完整 product schema、`sde.bundle/1` bundle 描述符（scan 网格与 product
    角色）、provenance，以及逐变量的 payload 引用。
*   payload 文件 — 由 `npz/3` 存储适配器写出的 NumPy `.npz` 分块，一律使用
    原生 dtype（绝不使用 pickle 对象）。`storage_layout: single` 时每个
    product 一个 `.npz`；`sharded` 时大变量拆分为按字节目标限定的分块文件。

恢复使用 `qphase.data.load_bundle(job_dir)`（core 的 `load_result` 在 resume
时走同一路径）：manifest 先被完整校验，product 以惰性方式重新打开，已注册的
`sde/1` bundle 适配器重建 `SDEDataBundle`——包括 scan 的 `axes`/`shape` 和逐点
的 `point_view(index)` 视图。
