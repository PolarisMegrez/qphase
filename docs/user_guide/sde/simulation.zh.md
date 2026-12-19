---
description: SDE 仿真指南
---

# SDE 仿真指南

`qphase_sde` 包提供了一个强大的计算引擎，用于在相空间中求解随机微分方程 (SDE)。其模块化设计允许用户灵活切换不同的积分方案和噪声模型。

## 概述

SDE 引擎主要求解以下形式的方程：

$$ d\mathbf{y} = \mathbf{a}(\mathbf{y}, t) dt + \mathbf{b}(\mathbf{y}, t) d\mathbf{W} $$

其中：
*   $\mathbf{y}$ 为状态向量（例如相空间坐标）。
*   $\mathbf{a}(\mathbf{y}, t)$ 为 **漂移 (Drift)** 向量。
*   $\mathbf{b}(\mathbf{y}, t)$ 为 **扩散 (Diffusion)** 矩阵。
*   $d\mathbf{W}$ 为维纳过程增量（噪声）。

## 仿真配置

要使用 SDE 引擎，需在任务配置文件（如 `job.yaml`）中进行相应配置。

```yaml
engine:
  sde:
    dt: 1e-3              # 时间步长
    t_max: 10.0           # 总仿真时间
    n_traj: 1000          # 轨迹数量
    integrator:           # 积分器配置
      name: "srk"         # 使用通用 SRK 求解器
      method: "heun"      # 具体方法 (heun, euler)
      tol: 1e-4           # 自适应步进的容差
    backend: "numpy"      # 计算后端 (numpy, torch, cupy)
```

### 关键参数

| 参数 | 类型 | 描述 |
| :--- | :--- | :--- |
| `dt` | `float` | 基础时间步长。对于固定步长求解器，此为实际步长；对于自适应求解器，此为初始步长猜测值。 |
| `t_max` | `float` | 仿真的结束时间（从 t=0 开始）。 |
| `n_traj` | `int` | 并行仿真的轨迹数量。 |
| `integrator` | `dict` | 数值求解器的配置。 |
| `backend` | `str` | 指定使用的计算后端。 |

### 轨迹逃逸保护

只有局部吸引子的模型在长时间随机演化中可能离开吸引域而数值仍然有限。在 `engine.sde` 上设置
`max_state_norm` 可在 PSD 等平稳分析之前拒绝这类轨迹；`state_check_interval_steps` 控制检查
节拍，加速器端只在到期的检查处同步。上限与模型、参数有关，应高于平稳涨落尺度，并在已知时接近
吸引域外缘；越过上限抛出 `TrajectoryDivergenceError`，不裁剪、不重置、不静默丢弃轨迹。

无论是否设置上限，**非有限的求解状态**都会以同一异常使该批失败：每个融合分块结束时、按配置
节拍以及批次**实际**结束的边界（包括被在线 observer 或自适应时钟提前结束的批次）都会核验求解
状态。统计量中的 `NaN`（例如单轨迹的标准误）不是求解状态，仍照常发布。

## 积分器

框架支持多种积分方案。选择积分器时需要在精度、稳定性和计算开销之间权衡。

### 可用方法

| 积分器 | 随机解释 | 强收敛阶 | 每步漂移/扩散求值次数 | 典型使用场景 |
| :-- | :-- | :-- | :-- | :-- |
| `euler_maruyama` | Itô | 0.5 | 1 | 大样本集合、加性噪声、速度优先于精度。 |
| `heun` (SRK) | Stratonovich | 合适假设下约 1.0 | 2 | Stratonovich SDE；加性噪声 Itô SDE。 |
| `milstein` | Itô | 1.0 | 1 + Jacobian | 需要对角/可交换乘性噪声且需要强一阶精度。 |

#### Euler–Maruyama

*   **更新规则**：`dy = a(y)·dt + L(y)·dW`。
*   **优点**：每步只需一次漂移和扩散求值；单步计算成本最低；与 CuPy 上的融合漂移+扩散核函数配合最好。
*   **缺点**：强收敛阶仅为 0.5，误差随 `dt` 线性累积，对刚性或多噪声系统需要很小的时间步。当扩散项强依赖状态且 `dt` 较大时，可能出现不稳定。
*   **适用场景**：加性或弱乘性噪声；主要关注统计矩的长时间轨迹；需要最小化 kernel 启动次数的 GPU 批量任务。

#### 随机 Heun（SRK 方法 `heun`）

这是 Stratonovich 预估-校正格式。只有在加性噪声情况下，或者已经对依赖状态的
Itô 扩散项完成相应漂移修正后，才能直接用于 Itô SDE。QPhase 不会自动完成这一
转换。

*   **更新规则**：使用 `y` 和预测值 `y_bar` 处的漂移与扩散做预测–校正。
*   **优点**：在 Stratonovich 解释下强收敛约 1.0 阶；对状态相关扩散比 Euler–Maruyama 更稳定；不需要 Jacobian。
*   **缺点**：每步需要两次漂移/扩散求值，计算量约为 Euler–Maruyama 的两倍。若 `dt` 过大，预测步可能放大瞬态。
*   **适用场景**：需要 Stratonovich 解释的乘性噪声；希望在不实现 Jacobian 的情况下获得比 EM 更好的路径精度。

#### Milstein

*   **更新规则**：`dy = a·dt + L·dW + 0.5·G·(dW² − dt)`，其中 `G` 是由扩散 Jacobian 构造的修正项。
*   **优点**：在 Itô 意义下强收敛 1.0 阶；无需像 Heun 那样做第二次求值即可捕捉乘性噪声的主导修正。
*   **缺点**：需要模型提供 `model.diffusion_jacobian`；Jacobian 求值可能较昂贵，且目前不在融合 CuPy 核函数覆盖范围内，因此 GPU 加速优势较小。当模型使用复噪声基且未提供兼容 Jacobian 时，当前实现会回退到 Euler–Maruyama。
*   **适用场景**：对角或可交换乘性噪声，需要 Itô 计算且强一阶精度。

### 稳定性与开销总结

*   **计算开销（低 → 高）**：`euler_maruyama` < `milstein`（Jacobian 便宜）≈ `heun` < `milstein`（Jacobian 昂贵）。
*   **强精度（低 → 高）**：`euler_maruyama` (0.5) < `heun` (~1.0) ≈ `milstein` (1.0)。
*   **乘性噪声**：Stratonovich 形式使用 `heun`，受支持的 Itô 模型使用 `milstein`；不能仅凭稳定性推断随机解释或收敛阶。
*   **GPU 批量化**：`euler_maruyama` 最受益于融合核函数，因为每步只需一次融合漂移+扩散求值。`heun` 目前需要两次融合求值；若实现完全融合的 Heun 核函数，可缩小这一差距。

### 自适应步进

`srk` 积分器支持基于 Richardson 外推（步长加倍法）的 **自适应步进**。这允许求解器在误差较高时（例如快速动力学期间）自动减小步长 `dt`，并在系统趋于稳定时增大步长，从而在保证精度的同时提高效率。

要启用自适应步进，只需在积分器配置中提供 `tol` (tolerance) 参数。

```yaml
integrator:
  name: "srk"
  method: "heun"
  tol: 1e-5  # 启用自适应步进，目标误差设为 1e-5
```

**注意**：即使启用了自适应步进，引擎也会对结果进行插值，以按照 `dt` 和 `return_stride` 定义的固定间隔保存数据。这确保了输出数据始终位于规则的时间网格上，便于后续分析。

**限制**：自适应步进暂不支持资源分区执行。误差控制的时间网格在整个融合 ensemble 上共享，因此 planner 会拒绝 `adaptive` 与 trajectory 分批（`trajectory_batching: required`，或显式小于 `n_traj` 的 `trajectory_batch_size`）的组合，也会拒绝资源预算被迫划分的 scan tile；`auto` 只尝试整批整片，预算容纳就通过。自适应任务必须能以单 batch、单 scan tile 放入预算；与固定步长运行不同，其结果不保证在重新分区后保持不变。

## 自定义模型

若需仿真自定义系统，用户需要定义一个实现 `SDEModel` 协议的模型类。这涉及指定 `drift` 和 `diffusion` 函数。

有关如何编写和注册自定义模型的详细信息，请参阅 [插件开发](../../dev_guide/plugin_development.md) 指南。

## 批量化参数扫描

SDE 扫描使用 job 顶层的显式 `ScanSpec`。scheduler 将一个 `ParameterGrid` 和一个
`ExecutionContext` 传给 SDE engine；扫描点不会展开为 scheduler job 或独立目录。
engine 在分配轨迹前验证时间网格与 analyser 带宽，并分别估算主机与设备上的状态、
噪声、轨迹和 analyser workspace；CuPy 后端配合主机 analyser 时也会检查主存预算。
资源策略只从 `ExecutionContext.resources` 对象读取，SDE 包不发现或
读取 SystemConfig 路径。

在批量运行中：

* engine 根据可用内存将扫描拆分为内部 tile，并可继续按 trajectory 分批。
* 合并结果以一个带命名 point view 的逻辑 SDE dataset 暴露。
* 保存时只有一个 job 目录和一个 artifact manifest，不会逐参数点建立目录。

当 analyser 已配置且 `trajectory_output: null` 时，每个 trajectory batch 会依次完成积分、
分析和释放。periodogram、Welch 与 multitaper PSD estimator 均支持该维度的在线聚合，
并保持现有 `psd`、`psd_std`、`psd_sem` 字段及各自的时间分辨率。固定的逻辑 RNG
group 保证相同 seed 下结果不依赖 scan tile 和物理 trajectory batch 大小。每个参数点的
随机流按 `rng_group_size`（默认 64）条连续 trajectory 构成的逻辑 group 派生，因此物理
batch 必须覆盖完整 group：预算驱动的 batch 会向下取整到 group 的整数倍，显式指定的
`trajectory_batch_size` 若不是整数倍会被拒绝，连一个 group 都放不下的预算会在规划期
报错并提示减小 `rng_group_size`。group 大小是数值 provenance：相同取值在任意合法
batch 划分下复现完全相同的随机流，不同取值则抽到不同但分布等价的 realization。
专用 `allan_variance` analyser 也支持该路径：它拼接逐轨迹 Allan 统计量，重新计算系综
SEM 与有效非重叠窗口数，并在 `trajectory_output: null` 时不写出采样轨迹。
在 CuPy 下 Allan 分析本身在设备端原生执行：按 `device_chunk_trajectories` 行分块的
轨迹在 GPU 上归约，相位无论输入精度如何均以 float64 累积，仅逐轨迹 tau 表与最终
统计量传回主机。位于主机端的输入则按模式、按 `transfer_chunk_samples` 有界时间块
传输；启用多个 Allan 模式也不会要求在主机端同时复制完整的多模式记录。
`coherence_matrix`、`moment_statistics` 与 `quadratic_moments` 也支持相同的
trajectory batch 合并协议。`quadratic_moments` 在有界时间分块中计算命名
Hermitian 二次型，并保留到四阶的逐轨迹矩摘要。
分别保留紧凑的一阶矩阵和 c-number 四阶矩。后者按有界时间分块归约，不会在复数轨迹
之外再分配一份完整强度时序。

`trajectory_batching` 可取 `auto`（默认）、`off` 或 `required`；
`trajectory_batch_size` 是诊断/benchmark 用的可选覆盖，生产任务通常应留空，由当前
主机/设备资源决定。`auto` 且未显式给定时，planner 枚举逻辑 RNG group 的所有整倍数
到整点批量，把 S 个扫描点切成 `T = ceil(S / P)` 个长度相差至多 1 的连续区间（多出
的点放最后），选择并行轨迹数 `P x B` 最大的候选；并列时依次取更少工作单元、更少分片
与更大批量。只有合法候选参与搜索：图或归约器不支持分批时，该候选被从搜索中剔除，
而不是让整个任务被拒绝。`required` 保持原语义：物理批量不超过一个逻辑 RNG group；
显式的 `trajectory_batch_size` 只作为单一候选被尊重。`off` 表示整个 ensemble 就是一个
物理点：它是唯一候选，显式的 `trajectory_batch_size` 被忽略。自适应步进下 `auto` 同样
只以整批整片为候选，能放进预算就通过，否则报预算错误。若单条 trajectory 加 analyser
accumulator 仍无法放入预算，planner 会在积分前给出内存估算错误。

`checkpoint.level: batch` 下，一个工作单元是同一分片的同一物理批；CuPy 只能按批重放，
恢复时正在跑的单元整体重做，因此加大物理批量是拿恢复粒度换吞吐，计划通过所报告的
单元几何给出预计提交间隔。快照带 planner 版本与执行布局，另一套切分写出的快照会被
拒绝而不是被重新切片。增大 `analysis_stride` 会缩小记录信号和 FFT，
更粗的 `trajectory_output.stride` 会缩小发布轨迹，但都不会减少积分步数。

显式设置 `trajectory_output: {stride: N}` 时，CuPy 路径先在设备上完成 analyser，再把需要保留的轨迹
转移到主机以供序列化；该传输及主存峰值包含在 execution plan 中，不会关闭 GPU 积分。

## 在线 Observer

observer 是在积分过程中检查实时状态的插件，不得修改状态或消耗 RNG。它与 analyser
职责不同：observer 可以请求整批控制流动作，analyser 则消费已经记录的轨迹。

```yaml
observer:
  first_passage:
    rule: state_norm
    direction: above
    threshold: 100.0
    check_interval_steps: 100
    debounce_checks: 2
    action: record
```

`observer.first_passage` 支持 `state_norm`、`mode_magnitude`、
`linear_projection` 和规范 R 坐标 `matrix_projection`。action 可取 `record`、
`stop_batch` 或 `fail_job`。未命中的轨迹按右删失处理，保存为
`first_hit_time=NaN`、`first_hit_step=-1`。

在 CuPy 下，observable 和 debounce mask 均留在设备侧，只把新确认事件的索引和值传回
主机。observer cadence 会把 fused chunk 钳制到准确的检查步，但不会关闭 CuPy 后端或
融合 kernel。进度仍通过原有 engine reporter 按实际完成的 trajectory-step 上报。较短
cadence 可能降低吞吐，并在 execution plan 中记录为 `effective_chunk_steps`。

observer 实现返回通用 `ObserverDecision`，并自行负责 trajectory-batch payload 合并
及 fused scan payload 拆分。因此每个 point view 只包含本参数点的轨迹事件，并重新计算
聚合计数。
SDE engine 只调度检查和执行 `stop_batch`/`fail_job`，不解释插件专用字段。

## 轨迹诊断

`analyser.trajectory_diagnostics` 提供减量时域诊断：复一阶相干性及模型拟合、角频率
Allan 方差、无重叠 block 统计与频谱、平稳性判据，以及可选的规范 R 矩阵投影。它适合
有选择的减量实验，不适合不受约束地处理超大完整轨迹。

当前实现会在主机端物化输入。CuPy job 因而会在采样后发生显式 device-to-host 传输，
但不会改变积分后端。除非确实需要完整坐标轨迹，否则应保持
`matrix_projection_keep_coordinates: false`。该 analyser 已向 planner 声明主机执行、
完整轨迹需求与 workspace；其 coherence、Allan、block spectrum、矩阵投影和平稳性
内部 child 共享一次主机物化与规范坐标构造，并不成为 scheduler job。时域流式诊断仍
属于后续工作。

生产级 Allan 扫描应优先使用 `analyser.allan_variance`，而不是开启
`trajectory_diagnostics` 内部的 Allan child。下游 `analyser.allan_scaling` job 可在不保存
原始轨迹的条件下检测共同长时白 FM tau 窗口、执行逐轨迹 bootstrap 并检验扫描指数。
这属于 trajectory batching 加积分后减量，而不是时间流式计算：单条物理轨迹记录仍须
能够放入资源预算。

当 trajectory batching 与参数扫描同时启用时，每个 scan tile 仍作为一个融合后端负载
积分。每个 scan 点维护独立 reducer 状态，因此改变 tile 或 trajectory-batch 边界不会
改变参数/RNG 配对或 sampling uncertainty。只有直接消费 trajectory 的 analyser 需要
reducer；下游图节点在归约完成后只执行一次。若已发布的 ragged 产品必须跨多个 scan tile
组合，planner 会在积分开始前拒绝该任务。

## 纯 CPU 时间流式示例

下面的小型 CPU 工作流使用 `time_streaming: required`、不发布轨迹，并做分段矩归约。
它在任何有 NumPy 后端的机器上有效；`--plan` 只检查逻辑工作流而不执行：

```yaml
schema: qphase.workflow/2
id: stream_cpu_example
title: CPU time-streaming example
collection: examples
jobs:
  - name: stream_cpu
    save: true
    engine:
      sde:
        t0: 0.0
        t1: 1.0
        dt: 0.01
        n_traj: 8
        seed: 7
        ic: [["1.0+0.0j", "0.0+0.0j", "0.0+0.0j"]]
        analysis_stride: 1
        record_modes: [0, 1, 2]
        trajectory_output: null
        trajectory_batching: required
        trajectory_batch_size: 4
        rng_group_size: 4
        time_streaming: required
    backend:
      numpy: {float_dtype: float64}
    integrator:
      cayley_maruyama: {fused: auto, chunk_steps: 16, max_modes: 16}
    model:
      kerr_3mode:
        omega_a: 0.0
        omega_b: 0.2
        omega_c: -0.2
        chi: 0.001
        gamma_a: 1.0
        gamma_b: 0.5
        gamma_c: 1.0
        g_ab: 0.1
        g_ac: 0.05
    analyser:
      moment_statistics:
        modes: [0, 1, 2]
        time_blocks: 2
        min_block_samples: 8
        time_chunk_samples: 32
```

```bash
qphase run stream_cpu_example --plan
qphase run stream_cpu_example
```

请通过公开读取层核对产品，而不是按行数猜测网格：观测窗口有 100 个积分步、
101 个全状态；计划里的有界工作集（`budget.bounded_working_bytes`）远小于
`budget.materialized_record_bytes`；产品 metadata 写明采样网格与分段：

```python
import numpy as np
from qphase.data import load_products

products = load_products(session_dir / "stream_cpu")
moments = products["moment_statistics"]
assert int(np.asarray(moments.handle("n_samples").materialize())) == 101
assert np.isclose(float(np.asarray(moments.handle("dt").materialize())), 0.01)
assert float(np.asarray(moments.handle("t0").materialize())) == 0.0
assert moments.attributes["moment_family"]["family_id"] == "sde-occupation-moments"
assert "trajectories" not in products
```

## 多时刻表达式示例

下面的示例从两个复振幅构造四个实通道。对每个锚点 `n`，分别取
`conj(alpha_1[n]) * alpha_0[n]` 与
`conj(alpha_1[n]) * (alpha_0[n+1] - alpha_0[n])` 的实部和虚部。
第二个乘积使用模式 0 的前向差分，模式 1 的振幅始终取自左端点。

```yaml
analyser:
  trajectory_statistics:
    time_blocks: 4
    observables:
      left_0_real:
        - factors:
            - {mode: 1, conjugate: true}
            - {mode: 0, lag: 0}
          part: real
          scale: 1.0
      delta_0_real:
        - factors:
            - {mode: 1, conjugate: true}
            - {mode: 0, lag: 1}
          part: real
          scale: 1.0
        - factors:
            - {mode: 1, conjugate: true}
            - {mode: 0, lag: 0}
          part: real
          scale: -1.0
      left_0_imag:
        - factors:
            - {mode: 1, conjugate: true}
            - {mode: 0, lag: 0}
          part: imag
          scale: 1.0
      delta_0_imag:
        - factors:
            - {mode: 1, conjugate: true}
            - {mode: 0, lag: 1}
          part: imag
          scale: 1.0
        - factors:
            - {mode: 1, conjugate: true}
            - {mode: 0, lag: 0}
          part: imag
          scale: -1.0
```

也可以将相同的表达式传给 `multitime_observable`，再用
`trajectory_statistics: {channels: [...]}` 统计其输出。两种写法使用相同的锚点。

每条轨迹有 `S` 个采样状态时，最大滞后为 1，因此四个通道都使用 `S - 1` 个锚点。
每个扫描点的 `per_trajectory_sum` 形状为 `(n_trajectories, 4)`，
列顺序见 `channel_names`。各段计数满足 `sum(block_count) == n_samples == S - 1`。
采样间隔为 `dt_integration * analysis_stride`。同一任务中直接统计状态的
`moment_statistics` 仍使用全部 `S` 个采样状态。

## Kernelized Terms（CuPy 核函数）

部分内置模型为 CuPy 后端提供了可选的**融合漂移+扩散核函数**。当核函数可用且任务使用 `backend: cupy` 时，积分器会优先使用核函数路径，而不是分别调用 Python 的 `drift` 和 `diffusion` 方法。这样可以消除 Python 层调度开销，并将两项计算融合到一次 CUDA 启动中。

当前支持 CuPy 核函数的模型：

* `model.vdp_2mode`
* `model.kerr_2mode`
* `model.crosskerr_2mode`
* `model.kerr_3mode`
* `model.kerr_full_3mode`
* `model.pair_hopping_2mode`

核函数化是**自动的**；任务文件中不需要显式开关。如果模型声明支持当前后端，积分器就会使用它；否则会回退到标准 Python 实现。因此，在 `numpy` 和 `cupy` 之间切换 `backend` 始终能产生正确结果。

### 示例：CuPy 核函数工作流

```yaml
scan:
  axes:
    omega_a:
      target: model.vdp_2mode.omega_a
      values: [0.001, 0.00251189, 0.01]
engine:
  sde:
    t0: 0.0
    t1: 2000.0
    dt: 0.1
    n_traj: 20
backend:
  cupy:
    float_dtype: float32
    device: cuda
model:
  vdp_2mode:
    omega_a: 0.001
    omega_b: 0.0
    gamma_a: 2.0
    gamma_b: 1.0
    Gamma: 0.00001
    g: 0.5
```

由于 `omega_a` 包含三个值且后端为 CuPy，SDE adapter 会构造一个 `3 * 20`
trajectory ensemble，`vdp_2mode` kernel 在融合 CUDA kernel 中计算它；scheduler
仍然只看到一个逻辑 job。
