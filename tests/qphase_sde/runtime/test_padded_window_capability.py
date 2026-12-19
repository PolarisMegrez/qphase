"""§6.2 (M10b ruling 4): a padded window is a declared capability.

A streamed delivery can carry ``valid_length < n_new`` — the sampled-product
model leaves trailing padding in a window. Whether such a window may reach a
consumer is now the consumer's own declaration: ``supports_padded_window``
defaults to ``False`` and the runtime refuses a padded delivery at every entry
(the per-point one, the batched tile one and each transform view) instead of
letting a consumer fold padding as data. These cases pin the declaration, the
refusal and its opt-in.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerCapabilities,
    TimeConsumerSchema,
    require_declared_padding,
)
from qphase_sde.runtime.streaming import (
    CompiledTimeConsumer,
    TimeConsumerSchedule,
)

DT = 0.5


class _Consumer:
    """A minimal time consumer whose padding declaration is configurable."""

    def __init__(self, *, supports_padded_window: bool = False) -> None:
        self._padded = bool(supports_padded_window)
        self.seen: list[int] = []

    def capabilities(self) -> TimeConsumerCapabilities:
        return TimeConsumerCapabilities(
            kind="time_reduction",
            supports_padded_window=self._padded,
            supports_restore=True,
        )

    def prepare(self, schema: TimeConsumerSchema, plan: Any, backend: Any) -> Any:
        del schema, plan, backend
        return {"samples": 0}

    def consume(self, chunk: TimeChunk, state: Any, context: Any) -> Any:
        del context
        self.seen.append(int(chunk.valid_length))
        state["samples"] += int(chunk.valid_length)
        return None

    def finalize(self, state: Any, end: TimeChunkEnd) -> Any:
        del state, end
        return {}

    def checkpoint(self, state: Any) -> dict[str, Any]:
        return dict(state)

    def restore(self, snapshot: Any, plan: Any, backend: Any) -> Any:
        del plan, backend
        return dict(snapshot)


def _compiled(consumer: _Consumer, *, planned: int) -> CompiledTimeConsumer:
    from qphase_sde.contracts.analyser import TimeStreamingDeclaration

    declaration = TimeStreamingDeclaration()
    return CompiledTimeConsumer(
        node_id="analyser.pad",
        label="pad",
        output_name="pad",
        consumer=consumer,
        declaration=declaration,
        capabilities=consumer.capabilities(),
        columns=(0,),
        modes=(0,),
        recorded_channels=1,
        input_modes=(0,),
        input_dtype="complex128",
        planned_samples=int(planned),
        input_samples=int(planned),
    )


def _schedule(compiled: CompiledTimeConsumer, *, planned: int) -> TimeConsumerSchedule:
    return TimeConsumerSchedule(
        (compiled,),
        plan=type("Plan", (), {"checkpoint_plan": None})(),
        backend=NumpyBackend(),
        point_indices=(0,),
        n_traj_per_point=1,
        dt=DT,
        t0=0.0,
        planned_samples=int(planned),
        dtype="complex128",
        trajectory_start=0,
    )


def _chunk(*, n_new: int, valid: int, start: int = 0) -> TimeChunk:
    stop = start + n_new
    return TimeChunk(
        samples=np.zeros((1, n_new, 1), dtype=np.complex128),
        modes=(0,),
        sample_start=start,
        sample_stop=stop,
        t0=start * DT,
        dt=DT,
        valid_length=int(valid),
        end=TimeChunkEnd(
            final=True, steps_completed=int(valid), total_steps=int(valid),
            valid_samples=int(valid),
        ),
        point_index=0,
        step_range=(start, stop),
    )


def test_an_undeclared_consumer_is_refused_a_padded_window_at_the_point_entry():
    consumer = _Consumer(supports_padded_window=False)
    compiled = _compiled(consumer, planned=8)
    schedule = _schedule(compiled, planned=8)
    with pytest.raises(ValueError, match="does not declare supports_padded_window"):
        schedule.consume_one(compiled, 0, _chunk(n_new=4, valid=3))
    assert consumer.seen == [], "the consumer never saw the padded window"

    # An unpadded window of the same shape is delivered as before.
    schedule.consume_one(compiled, 0, _chunk(n_new=4, valid=4))
    assert consumer.seen == [4]


def test_a_declared_consumer_receives_the_padded_window_with_its_valid_prefix():
    consumer = _Consumer(supports_padded_window=True)
    compiled = _compiled(consumer, planned=8)
    schedule = _schedule(compiled, planned=8)
    schedule.consume_one(compiled, 0, _chunk(n_new=4, valid=3))
    assert consumer.seen == [3]


def test_the_tile_entry_applies_the_same_declaration():
    from qphase_sde.contracts.streaming import TimeTileChunk

    for declared, expected in ((False, "does not declare"), (True, None)):
        consumer = _Consumer(supports_padded_window=declared)
        compiled = _compiled(consumer, planned=8)
        schedule = _schedule(compiled, planned=8)
        tile = TimeTileChunk(
            samples=np.zeros((1, 4, 1), dtype=np.complex128),
            modes=(0,),
            columns=(0,),
            source_modes=(0,),
            point_indices=(0,),
            sample_start=0,
            sample_stop=4,
            t0=0.0,
            dt=DT,
            valid_length=3,
            end=TimeChunkEnd(final=True, valid_samples=3, total_steps=3),
            sequence=0,
        )
        if expected is None:
            schedule.consume_tile(tile)
        else:
            with pytest.raises(ValueError, match=expected):
                schedule.consume_tile(tile)


def test_the_guard_names_the_entry_and_accepts_a_full_window():
    chunk = _chunk(n_new=5, valid=5)
    require_declared_padding(
        chunk, label="stats", entry="consume", supports_padded_window=False
    )
    padded = _chunk(n_new=5, valid=2)
    with pytest.raises(ValueError, match="consume entry"):
        require_declared_padding(
            padded, label="stats", entry="consume", supports_padded_window=False
        )
    require_declared_padding(
        padded, label="stats", entry="consume", supports_padded_window=True
    )


def test_every_production_consumer_declares_its_padding_policy():
    """The statistics plugins and the transform chain all declare ``False``."""
    from qphase_sde.analyser.moment_statistics import (
        MomentStatisticsAnalyser,
        MomentStatisticsConfig,
    )
    from qphase_sde.analyser.multitime_observable import (
        MultitimeConfig,
        MultitimeObservableAnalyser,
    )
    from qphase_sde.analyser.trajectory_statistics import (
        StatisticsConfig,
        TrajectoryStatisticsAnalyser,
    )

    moment = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[0, 1], time_blocks=2, min_block_samples=2)
    )
    stats = TrajectoryStatisticsAnalyser(
        StatisticsConfig(
            observables={
                "left_0_real": [
                    dict(
                        factors=[
                            dict(mode=0, conjugate=True),
                            dict(mode=1, lag=1),
                        ],
                        scale=1.0,
                        part="real",
                    )
                ]
            },
            time_blocks=2,
        )
    )
    for analyser in (moment, stats):
        consumer = analyser.time_consumer()
        capabilities = consumer.capabilities()
        assert capabilities.supports_padded_window is False, type(analyser).__name__
    transform = MultitimeObservableAnalyser(
        MultitimeConfig(
            observables={
                "two_mode": [
                    dict(
                        factors=[
                            dict(mode=0, conjugate=True),
                            dict(mode=1, lag=1),
                        ],
                        scale=1.0,
                        part="real",
                    )
                ]
            }
        )
    )
    consumer = transform.time_consumer()
    assert consumer.capabilities().supports_padded_window is False
