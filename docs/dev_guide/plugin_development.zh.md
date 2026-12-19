---
description: 插件开发指南
---

# 插件开发指南

本指南概述了为 QPhase 框架开发扩展（插件）的过程。最常见的扩展点是 **模型**，它定义要仿真的物理系统。

## 插件契约

QPhase 使用**结构化子类型**（鸭子类型）。如果一个类满足相应协议（例如 `PluginBase`、`ModelBase`）定义的接口契约，则它被识别为有效插件。从框架基类继承是可选的，但不是必需的。

要实现插件，需要三个组件：
1.  **配置模式**：定义参数的 Pydantic 模型。
2.  **实现类**：包含逻辑的类。
3.  **注册**：插件注册表中的条目。

---

## 1. 定义配置模式

参数使用 **Pydantic** 模型定义。这确保了严格的类型验证和自动文档生成。

```python
from pydantic import BaseModel, Field

class MyModelConfig(BaseModel):
    """MyModel 的配置模式。"""

    # 必需参数（无默认值）
    chi: float = Field(..., description="Nonlinearity strength")

    # 带默认值的可选参数
    kappa: float = Field(1.0, gt=0, description="Decay rate (must be positive)")
```

---

## 2. 实现逻辑

实现类必须在其构造函数中接受配置对象和后端实例。

**关键要求**：所有数学操作必须使用注入的 `backend` 实例（按惯例为 `self.xp`）执行。直接使用 `numpy` 或 `torch` 会破坏硬件无关性。

### 示例：SDE 模型实现

SDE 模型通常实现 `drift` 和 `diffusion` 方法。

```python
from typing import Any, ClassVar
from qphase.backend.xputil import get_xp

class MyModel:
    # 注册表的元数据
    name: ClassVar[str] = "my_model"
    description: ClassVar[str] = "Kerr oscillator with additive noise"
    config_schema: ClassVar[type] = MyModelConfig

    def __init__(self, config: MyModelConfig, **kwargs: Any):
        self.cfg = config
        # 后端从 drift/diffusion 中的数据推断

    def drift(self, state: Any, t: float, params: dict) -> Any:
        """
        计算确定性漂移向量：A(X, t)
        dx = A(X, t)dt + B(X, t)dW
        """
        xp = get_xp(state)
        x = state
        chi = self.cfg.chi
        kappa = self.cfg.kappa

        # 使用 xp 进行张量操作
        # -1j * chi * |x|^2 * x - kappa * x
        term1 = -1j * chi * (xp.abs(x)**2) * x
        term2 = -kappa * x
        return term1 + term2

    def diffusion(self, state: Any, t: float, params: dict) -> Any:
        """
        计算扩散矩阵：B(X, t)
        """
        xp = get_xp(state)
        # 加性噪声：返回标量或常量张量
        return xp.sqrt(self.cfg.kappa)
```

### 示例：分析器实现

Analyser 通过 ProductGraph 消费并生成 typed data products。

```python
from typing import Any, ClassVar
import numpy as np
from qphase.backend.base import BackendBase
from qphase.data import (
    DataKind, ProductDeclaration, ProductRequirement, ProductSchema,
    StatisticsDataset, VariableSchema,
)
from qphase_sde.analyser.base import Analyser

class MyAnalyser(Analyser):
    name: ClassVar[str] = "my_analyser"
    description: ClassVar[str] = "Calculates mean photon number"
    config_schema: ClassVar[type] = MyAnalyserConfig

    def __init__(self, config: MyAnalyserConfig, **kwargs: Any):
        self.cfg = config

    def input_requirements(self):
        return [ProductRequirement(
            name="trajectories", kind=DataKind.TIME_SERIES,
            required_fields=["alpha"],
        )]

    def output_specs(self, *, label: str):
        return (ProductDeclaration(
            name=label, kind=DataKind.STATISTICS,
            quantity="mean_power", fields=["mean_power"],
        ),)

    def execute(self, inputs, *, backend: BackendBase, label: str,
                metadata=None, context=None):
        del backend, metadata
        if context is not None and context.cancellation is not None:
            context.cancellation.raise_if_cancelled()
        alpha = inputs["trajectories"].handle("alpha").materialize()
        mean_power = np.asarray(np.mean(np.abs(alpha) ** 2))
        schema = ProductSchema(
            kind=DataKind.STATISTICS,
            variables=[VariableSchema(
                name="mean_power", dtype="float64", value_domain="real",
                quantity="mean_power",
            )],
        )
        return {label: StatisticsDataset.from_arrays(
            schema, {"mean_power": mean_power}, owner="my_package",
        )}
```

### 示例：带清单的引擎实现

引擎协调仿真。它们必须使用 `EngineManifest` 声明其依赖项。

插件要求随任务类型变化的引擎（如 SDE 引擎）可改为在清单上声明
`task_profiles`/`profile_selector` 点路径；编译器随后按选定的任务
profile 校验，而不再使用旧的 `required_plugins`/`input_plugins` 集合。

```python
from typing import ClassVar
from qphase.core.protocols import EngineManifest

class MyEngine:
    name: ClassVar[str] = "my_engine"
    description: ClassVar[str] = "Custom simulation engine"
    config_schema: ClassVar[type] = MyEngineConfig

    # 声明依赖项
    manifest: ClassVar[EngineManifest] = EngineManifest(
        required_plugins={"model", "backend"},
        optional_plugins={"analyser"}
    )

    def __init__(self, config: MyEngineConfig, plugins: dict):
        self.cfg = config
        self.model = plugins["model"]
        self.backend = plugins["backend"]
        # 处理可选插件
        self.analyser = plugins.get("analyser")

    def run(self, input_data=None, *, context=None):
        # ... 仿真循环 ...
        pass
```

SDE analyser 应继承 `qphase_sde.analyser.base.Analyser`。基类提供保守的 planner 默认值；
当 analyser 会转移完整轨迹、支持 trajectory batching/time streaming，或分配较大
workspace 时，应使用 `AnalyserExecutionCapabilities` 覆盖
`execution_capabilities()`，并在
`workspace()` 中给出主机/设备字节估算。在真正实现公开 accumulator/stream
协议之前不得声明支持 batching/streaming；这些声明会直接参与内存规划，并非仅作文档。

### 时间流式分析器的最小接口

时间相位分析器必须同时具备契约的**两半**；只有声明没有实现在规划期即被拒绝
（`TimeConsumerContractError` 转为带定位的 `TimeBlocker`），只有实现没有声明则
永远不会进入时间相位。

```python
class MyAnalyser(Analyser):
    name: ClassVar[str] = "my_analyser"
    config_schema: ClassVar[type] = MyConfig

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            preferred_location="backend",
            supports_trajectory_batching=True,
            supports_time_streaming=True,
            supports_scan_tiling=True,
            time_streaming=TimeStreamingDeclaration(
                max_lookahead_samples=1,      # 前向延迟 L（采样单位）
                real_channels=12,             # 一次物化的通道数 A
                statistical_blocks=4,         # 统计段数 K
                retains_covariance=True,      # O(A^2) 累加量
                state_bytes_per_trajectory=…, # 逐轨迹跨块状态（样本后端上的累加器）
                state_bytes_per_point=…,      # 每点跨块状态（样本后端上的累加器）
                host_state_bytes_per_trajectory=…,  # 逐轨迹 host 计数器
                host_state_bytes_per_point=…,       # 逐点 host 计数器
                requires_known_length=True,   # 分段依赖最终长度
                supports_early_termination=False,
                sampling_stride=None,         # None 表示使用计划的单一分析网格
            ),
        )

    def time_consumer(self):                  # 契约的实现一半
        return MyTimeConsumer(self)           # capabilities/prepare/consume/
                                              # finalize/checkpoint/restore
```

`time_consumer()` 返回的消费者协议提供运行时按序调用的方法：`capabilities()`
（`TimeConsumerCapabilities`）、`resolve_capabilities(schema)`（针对真实输入流的
最终声明）、`prepare(schema, plan, backend)`（每个节点每个扫描点的独立状态）、
`consume(chunk, state, context)`（折叠借用视图；变换返回 `TimeChunk`，归约返回
`None`）、`finalize(state, end)`（完整系综的 typed 产品）、`checkpoint(state)` /
`restore(snapshot, plan, backend)`（声明 `supports_restore=True` 时完整可移植的
跨块状态）以及可选的 `close(state)` 资源释放。在块边界使用传入的 context 取消钩子；
不得保留块数组引用。

可选钩子：`resolve_time_streaming(schema)` 与消费者的 `resolve_capabilities(schema)`
按真实输入流（通道数、dtype、样本数）解析**最终**声明，并在最终层再次互检。

另一个可选钩子 `reduction_spec(schema)` 以只读的
`contracts.reduction.ReductionSpec` 描述消费者**归约什么**：解析后的输入（来源、
模式到列的映射、dtype、长度、实际 `sample_dt`、历史与前视）、观测量（已编译的延迟
乘积表达式或结构化的占据数描述）、累计（逐轨迹与逐段的和、计数、精度、协方差合并
规则）、范围（锚点网格、统计段边界、空窗口与尾块行为）和执行（选中的实现与回退
原因、模板版本、通道分组、状态布局、所需工作区、恢复协议版本）。它只由已校验的
配置和已解析的输入 schema 求出：不分配、不编译、不抽取随机数，计划按节点报告它。
普通 `TimeConsumer` 无须实现；没有描述、或描述声明仍走通用实现时，计划器保持通用
实现并记录原因。两种实现写入同一组状态数组，因此回退不会改变已发布产品或检查点。
`numerics.reduction_cuda.prepare_fused_reduction` 把描述变成 CuPy job 运行的生成
内核；测试用 `numerics.reduction_cuda.forced_reduction_implementation` 强制选择，
不新增 YAML 开关。

可选的跨扫描点批量入口让同一插件实例一次读取整个 tile：在能力中声明
`batched_delivery = True`，并实现 `prepare_tile(schemas, plan, backend, columns=...)`
与 `consume_tile(tile_chunk, tile_state, context)`。`TimeTileChunk` 是借用的点优先
视图 `(P * B, U, D)`，携带绝对 `point_indices`、把所选 `columns` 映射到该视图源列的
列映射，以及可选的按点有界 `history`（`TileHistory`，每点一个 `ChunkHistory`）。`P`
为 tile 点数、`B` 为真实批量（尾批就是它的真实长度）、`U` 为新样本数、`D` 为该节点
输入列数；空交付、单点、单轨迹、列子集和合法非连续视图都是普通描述，不为取视图复制
整个 tile。调度器仍逐点检查下一样本索引、预期总数、块序号、轨迹绝对起点、有效时间与
终止状态，每个节点仍恰好收到一份正确输入，共享 transform 只求值一次，不能安全批量的
分支继续走原逐点调度。两个插件对自己的根归约使用该入口；第三方插件无须实现。

只折叠窗口**有效前缀**的消费者必须用 `capabilities().supports_padded_window = True`
声明（默认 `False`）。运行时在每个入口统一判定——逐点 `consume`、批量 `consume_tile`
以及 transform 交给后继的每个视图——对未声明的消费者在调用前就以
`valid_length < n_new` 拒绝，绝不把填充当数据折叠。两个生产统计插件声明了该能力，
但仍以 `contracts.streaming.require_unpadded_window` 拒绝填充窗口。

### 模型内核提供者：噪声布局与缩放

融合分块内核可通过其模型内核提供者（`models/kernels/base.py`）声明两项可选能力：
`chunk_noise_layout()` 说明它读取的物理布局，`chunk_noise_scale()` 说明内核是否自己
乘 Wiener 增量的 `sqrt(dt)`。不声明即历史约定：步优先的 `(C, B, Z)` 块由引擎缩放，
所有不作声明的提供者行为不变。声明逻辑组块布局的提供者每个逻辑 RNG group 收到一段
连续的 `(C, c_g, Z)` 块（每组仍由同一生成器的一次调用抽取，随机流与下一次抽样逐位
相同）；地址按真实组大小与噪声维数在运行期计算，不写死常数。两个方向上的声明不匹配
都会以错误拒绝，而不是按错误约定读取。规划只对未声明该布局的提供者计入回退临时量；
此外后端只对连续的 float64 目标原地写入，所以 float32 噪声缓冲在两种布局下都计入
float64 抽取与转换副本。计划报告记录解析出的声明（`fused_chunk_layout`、
`noise_scale_execution` 取 `in_kernel` 或 `engine`、`fused_chunk_layout_reason`），
每次运行的元数据记录实际读取的布局（`noise_layout`：declared、resolved、回退的
`reason`、`scale_execution`），因此物理布局或缩放执行位置的变化在计划与运行里都可见，
而不只体现在数值上。

另一个可选钩子 `time_streaming_modes()` 声明时间消费者读取哪些**输入通道**：不实现时
按 `config.modes` 选列；返回 `None` 表示读取全部输入通道（`coherence_carrier` 即如此：
它的 `modes` 是「测量哪些裸模读出」，而读出矩阵需要完整的已记录模式向量）。

**变换**（`kind="transform"`，输出 `TimeSeriesDataset`）从 `consume`/`finalize`
返回 `TimeChunk` 视图，并声明其输出契约：`anchor_lag_samples`（因缺少未来样本而
无法产生的尾部锚点数）、`output_modes`、`output_dtype`、`channel_names`、`units`。
**归约**（`kind="time_reduction"`，输出统计产品）的 `consume` 返回 `None`，
`finalize` 返回其 typed 产品。两者都必须声明是否保留历史
（`retains_history` / `max_history_samples`）、能否处理空块、能否接受更短的记录。

#### 所有权与计费规则

* 块的 `samples` 是**借用视图**：下一次融合积分调用就会覆写它。任何在 `consume`
  之后仍需保留的内容都必须复制（`contracts.streaming.owned_copy`）或折叠进累加量。
* `sample_start`/`sample_stop` 是本次调用**首次到达**的样本半开区间；已交付过的
  样本不会再次计入。`ChunkHistory` 携带运行时为保留历史的消费者持有的最近 `L`
  个样本（容量 `L + 1`）。
* 跨块状态按 `(node id, 扫描点)` 隔离：不同参数点、批次或 job 之间不得共享，
  也不得保留块数组的引用。
* `AnalyserWorkspaceRequest` 区分两个样本数量：`saved_samples` 是该节点流的**完整**
  有效样本数（只有真正持有整段流的产品——例如已发布的时序——才按它计费），
  `delivery_samples` 是单次调用最多交付的样本数。块内临时区按后者计费，因此 5000 万
  步的任务与短记录占用同等工作区。
* 累加使用 `float64`（或 `complex128`），样本计数至少 64 位；长记录叠加
  大偏置时使用补偿求和或成对合并。累加量留在样本所在的后端，只在 `finalize`
  把小摘要回传主机。
* `checkpoint(state)` / `restore(snapshot, plan, backend)` 是 `time` 恢复等级的
  接口：运行时在每个安全积分边界调用它们，因此载荷必须是**完整**的跨块状态
  （变换尚未交付的尾部也要在其中），且只用可移植的主机值
  （`contracts.snapshot.portable_snapshot_payload` 会转换并校验）。实现不了就保持
  `supports_restore=False`：规划期会拒绝为该分析器启用 `time` 恢复，`batch` 等级
  重放被中断的轨迹批次，不需要状态快照。

#### 必测边界

每个新的时间相位分析器至少要覆盖：

1. 每个统计量的**独立**全记录 NumPy 表达式（§15.1），不能只比较自身的两条路径；
2. 同一记录在多种分块下结果一致——含单样本块、大于记录的块、空块与素数长度块；
3. 所有边界：首个锚点、最后一个锚点、不构成锚点的尾部样本、`time_blocks`
   大于有效样本数；
4. 单轨迹（集合误差为 `NaN`，不是 `0`）与计数恒等式 `sum(block_count) == n_samples`；
5. 大偏置叠加小波动，并记录实际达到的精度；
6. 声明与实现不一致会被拒绝，以及早停被接受（长度无关的消费者）或被拒绝
   （依赖分段的消费者）；
7. 超长记录的**仅规划**运行，证明该节点的工作区不随总步数增长；
8. 每个声明 `supports_restore=True` 的消费者在块边界做 `checkpoint`/`restore`
   往返，逐值复现不中断运行的状态与产品；
9. 对变换加归约，两条图路径（变换后 `channels` 归约与直接 `observables` 归约）
   必须共享锚点网格、通道标签、单位与数值一致，且应用层紧凑产品读出要与独立的
   原始记录复算对照。

### Analyser 实例标签

`analyser` namespace 支持同一注册 implementation 的多个实例。mapping key 是
instance label，用于 ProductGraph node id、progress stage、input binding、publish
声明和默认输出 label；`plugin` 是 registry implementation name：

```yaml
analyser:
  raw_psd:
    plugin: psd
    config:
      measurement:
        complex_field: {channels: [0, 1], representation: complex}
  diagnostic_psd:
    plugin: psd
    config:
      measurement:
        complex_field: {channels: [2], representation: complex}
```

简写 `analyser: {psd: {...}}` 会规范化为 label=`psd`、plugin=`psd`。
Project defaults 先按 implementation name 解析，再应用 instance config。Compiled
job 与 snapshot 只保存规范化的 `{label: {plugin, config}}`；runtime 不从 label
重新推断 implementation。Label 必须是非空字符串，不能包含 `.`，也不能使用保留的
source name `input`。

### Batch-local ProductGraph 节点

`supports_trajectory_batching=True` 表示节点可以在一个物理 trajectory batch 内执行，
不表示节点自身必须有 reducer。无 reducer 的 batch-local 节点只有在全部输出均为
transient、全部 consumer 均属于 batch-local 子图且没有输出被发布时才合法。Reducer
节点组成 batch frontier，其完成产品重新进入 post-batch graph。无 reducer 的 published、
terminal 或跨 boundary 输出会在 planning 阶段被拒绝。这样一个 transform 每批只执行一次，
即可共享给多个 reducer consumer，且不会跨 batch 保留输出。
当前 reducer contract 只接受一个 Dataset 输出。Analyser `workspace()` 使用
`host_bytes` / `device_bytes` 声明逐点 invocation 内存；
`retained_host_bytes` / `retained_device_bytes` 声明输出组装与 finalize 期间必须保留的内存，
trajectory batching 启用时还包括跨 batch reducer state。planner 在单 batch 和多 batch 路径均计入
retained 内存，并将其按 scan tile 大小计算。`request.n_traj` 是候选物理 batch 大小，
`request.total_n_traj` 是每个 scan point 的完整 ensemble 大小。retained 估算必须覆盖 finalize 前仍被
持有的每份 payload、每批重复的固定 metadata/数组和 concatenate 保守余量；同一组 host 数组不应再次
计入 invocation 内存。

### 支持 Scan 的 Engine

scheduler 通过 `ExecutionContext` 传递 scan 与运行时服务。engine 负责数值执行
策略；core 不把 grid 展开成 job。

```python
from qphase.core.scan import execute_pointwise

def run(self, input_data=None, *, context=None):
    grid = None if context is None else context.parameter_grid
    if grid is None:
        return self.solve_one()

    rows = execute_pointwise(
        grid,
        self.solve_point,
        context=context,
        chunk_size=16,
    )
    return MyDatasetResult.from_points(grid, rows)
```

scan 结果应实现 `DatasetResultProtocol`：命名 `axes`、逻辑 `shape`、
`point_view(index)` 以及 `save_dataset(path, layout, shard_target_bytes)`。
这样下游可以使用 `dataset` 或惰性 `map` 输入，而不会把内部 tile 暴露为
scheduler job。engine 还可读取资源提示、报告进度、检查取消状态，并通过 context
保存已完成 chunk。

不要为资源包专用算法增加通用 core planner。trajectory fusion、batched Newton 或
model-specific tile 策略应保留在资源包内，并把 `ParameterGrid` 作为可移植输入契约。

### 子插件 slot

插件可以声明递归校验的 child selection，而不会把 child 变成 scheduler job。
child implementation 应注册在扁平、可复用的 namespace 中，父子关系由父 manifest
声明：

```python
from qphase.core.protocols import PluginManifest, SubpluginSlot

class SpectrumAnalyser:
    manifest = PluginManifest(
        subplugins={
            "estimator": SubpluginSlot(
                namespace="spectral_estimator",
                cardinality="one",
                default="periodogram",
                protocol="my_package.base:SpectralEstimator",
            )
        }
    )

    def __init__(self, config, *, subplugins=None):
        self.config = config
        self.estimator = subplugins["estimator"]
```

YAML slot 中必须只选择一个 implementation：

```yaml
analyser:
  spectrum:
    estimator:
      welch:
        nperseg: 4096
```

每个 child 仍是具有 `name`、`description`、`config_schema` 的标准插件。core 在
构造父插件前完成 cardinality、schema、protocol、循环和深度校验；父插件不得再次
访问 registry。child 不拥有 job 目录、artifact、独立进度流或 scheduler DAG node。

---

## 3. 注册

插件可以通过两种机制注册：

### A. 本地注册（开发）
在项目根目录创建 `.qphase_plugins.yaml` 文件。这将插件命名空间和名称映射到 Python 类路径。

```yaml
model.my_model: "plugins.my_physics:MyModel"
analyser.my_analyser: "plugins.my_analysis:MyAnalyser"
```

### B. 包注册（分发）
如果将插件作为 Python 包分发，请在 `pyproject.toml` 中使用标准入口点。

```toml
[project.entry-points.qphase]
"model.my_model" = "my_package.models:MyModel"
"analyser.my_analyser" = "my_package.analysis:MyAnalyser"
```

## 在线 SDE Observer 插件

在线 observer 应继承 `qphase_sde.observer.Observer`，声明严格的
`config_schema`，并实现 `initialize`、`observe` 与 `finalize`。`observe` 只返回
`None` 或 `ObserverDecision`；不得返回插件专用 action 字符串，也不得要求 SDE engine
解释其结果字段。observer 还负责 `merge_payloads` 与 `split_payload`，通常可通过基类的
`per_trajectory_keys` 与 `invariant_payload_keys` 声明完成。若 trajectory batch 合并或
fused scan 拆分后需要重算聚合计数，应覆盖 `_finalize_group_payload`。

observer 可以对实时状态使用 backend 数组运算，但不得修改状态或消耗 RNG。设备到主机
传输应限制为事件规模。插件专用错误详情放在 `ObserverDecision.details` 中，由 engine
统一包装为 `ObserverTriggeredError`。

## 可选：CuPy 核函数化的漂移与扩散项

对于那些每个时间步都需要多次求值的模型，你可以提供一个可选的**融合漂移+扩散核函数**。当活动后端为 CuPy 时，SDE 积分器会自动使用该核函数；如果核函数不可用或后端不是 CuPy，积分器会回退到标准的 `drift`/`diffusion` 方法。

### 协议

在模型类中添加两个可选方法：

```python
def has_kernelized_terms(self, backend: BackendBase) -> bool:
    """当 *backend* 有可用的融合核函数时返回 True。"""
    return str(backend.backend_name()).lower() == "cupy"

def kernelized_terms(
    self, y: Any, t: float, params: dict[str, Any], backend: BackendBase
) -> tuple[Any, Any]:
    """一次性返回整个集合体的 (drift, diffusion)。"""
    ...
```

* `has_kernelized_terms` 应当保持保守：除非核函数已在该后端上测试通过，否则返回 `False`。
* `kernelized_terms` 接收完整的状态集合体 `y`，形状为 `(n_traj, n_modes)`，以及模型参数。它必须返回与 `drift()` 和 `diffusion()` 形状相同的漂移和扩散张量。
* 参数可能是标量或逐轨迹数组（用于批量扫描），因此核函数包装代码必须先将它们广播到形状 `(n_traj,)` 再启动 kernel。

### 复用核函数缓存

模型专用 CUDA 的编译与缓存应与 model kernel 放在一起，而不属于 `qphase_sde`。
workspace model 提供 `models.kernels.cupy_utils.compile_cached_kernel`，按名称、
数据类型、编译选项和源码哈希在当前进程中缓存。

```python
from models.kernels.cupy_utils import compile_cached_kernel

def kernelized_terms(self, y, t, params, backend):
    import cupy as cp
    import numpy as np

    n = y.shape[0]
    rdtype = y.real.dtype
    if rdtype == np.float32:
        source = _MY_SOURCE.replace("$T$", "float").replace("$CT$", "float2")
        ctype = "complex<float>"
    else:
        source = _MY_SOURCE.replace("$T$", "double").replace("$CT$", "double2")
        ctype = "complex<double>"

    kernel = compile_cached_kernel("my_model_terms", ctype, source)

    # 将标量参数广播为逐轨迹数组。
    p = cp.full((n,), float(params["kappa"]), dtype=cp.float64)

    drift = cp.empty_like(y)
    diffusion = cp.zeros((n, n_modes, n_noise), dtype=y.dtype)
    kernel((blocks,), (threads,), (y, p, n, drift, diffusion))
    return drift, diffusion
```

建议将核函数实现放入对应积分方案的命名空间。完整示例请参阅 `models/kernels/euler_maruyama/vdp_2mode.py`。

若要实现积分器专用的 fused step 或 chunk，应编写 `ModelKernelPlugin`，并由 model 的
`kernel_plugins()` 注册。provider 需要声明 `scheme`、`backend_name` 和支持的
`operations`（`step`、`step_chunk` 或 `terms`）。这样 CUDA 公式仍归 model 所有，
SDE integrator 只消费稳定的 capability 接口。

RawKernel wrapper 必须明确输出所有权和 stream 完成语义。尤其不能在调用方可见的缓存
输出仍可能被写入，或 engine 可能复用的 noise buffer 仍可能被读取时直接返回。应始终
使用活动 CuPy stream；当外围 buffer 协议无法携带 CUDA event 时，在返回前建立完成边界。
测试必须同时覆盖独立 launch 和 `step -> chunk` 调用顺序；单次 kernel 数值对照无法发现
复用竞态。

### 数值实现版本

工作区插件没有可升级的发行版本。检查点记录的身份是定义模型类的模块的 SHA-256
（`qphase_sde.runtime.resume.source_fingerprint`），因此若数值改动只落在模型 import 的
**核函数模块**里而模型文件未变，恢复检查无法察觉。请在模型类内、也就是被指纹覆盖的文件
中声明融合数值路径的版本：

```python
class KerrFull3ModeModel(Kerr3ModeModel):
    numerical_implementation_version: ClassVar[str] = "cayley-schur3-v2"
```

配套规则：

* 凡改变该模型的外部核函数数值行为（新求解器、改变舍入的运算顺序、噪声约定变化），
  必须同步更新该字符串。真正使旧快照失效的是文件被修改，字符串说明改了什么。
* 版本声明写在模型模块内，不写在核函数模块内，也不作为用户可配置字段。
* 修改该字符串（或该文件的任意一行）会保守地使该模型**其他积分路径**的旧检查点失效。
  这一代价可接受：否则恢复会在另一条数值路径上静默计算。
* 恢复仍然只接受严格版本匹配。不提供兼容列表、迁移器或强制恢复选项；旧快照保持可读，
  在继续积分或产出任何产品之前被拒绝，且不会被改写。

### 私有替换点

单个 provider 内的代数更换是该 provider 的私有事项。
`models/kernels/cayley_maruyama/_schur3.py` 就是这样一个私有辅助：`kerr_full_3mode` 与
`collective_loss_kerr_3mode` 共用的三模复数 Schur 补化简。qpsgen 支撑的 provider 通过
`QPSGenCayleyCuPyKernel._schur_hook` 只替换生成的 advance 体；其他模型继续使用生成的
物理表达式和带主元消元。

这类路径绝不以正确性换速度：

* 只有当单个舍入单位的放大倍数低于 `eps**(1/4)` 时才使用化简（准备阶段的二阶块行列式、
  每步的 Schur 补）；
* 超出该范围时，用**同一**状态与**同一**噪声对**同一**方程做带主元求解，绝不裁剪分母、
  重抽噪声或降低精度；
* 主元消元后仍奇异的系统照旧除以零，产生非有限状态：无论是否设置 `max_state_norm`，运行时
  都会在任何产品产生之前拒绝，且批结束的边界（到达名义最后一步，或被观察者、自适应时钟提前
  结束）同样核验；
* 保护条件、阈值依据与回退路径都由定向用例覆盖，并预先规定与条件数相关的容差。
