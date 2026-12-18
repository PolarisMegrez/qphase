"""Shared driver for the M4b time-streaming analyser tests.

Every test drives the *streaming consumer* of an analyser with a synthetic
record cut into chunks and compares the emitted product with an independent
NumPy expression evaluated on the whole record (§15.1). The runtime-owned
history window a retaining consumer receives is simulated here with the same
capacity the plan bills (``L + 1`` samples), so a consumer that reads history it
never declared fails here and not only in the graph runtime.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.contracts.streaming import (
    ChunkHistory,
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerContext,
    TimeConsumerSchema,
)

from ..conftest import product_payload

__all__ = ["chunks", "stream_record", "payload"]


def chunks(n: int, sizes: list[int]) -> list[tuple[int, int]]:
    """Cut ``[0, n)`` into the repeated chunk sizes of ``sizes``."""
    ranges: list[tuple[int, int]] = []
    start = 0
    index = 0
    while start < n:
        step = sizes[index % len(sizes)]
        stop = min(n, start + step)
        ranges.append((start, stop))
        start = stop
        index += 1
    return ranges


def payload(products: Any, label: str) -> dict[str, Any]:
    """Flatten the typed product one consumer finalized."""
    return product_payload(products[label])


def stream_record(
    analyser: Any,
    data: Any,
    *,
    chunking: list[tuple[int, int]],
    modes: tuple[int, ...] | None = None,
    dt: float = 1.0,
    t0: float = 0.0,
    history: int = 0,
    label: str | None = None,
    valid_samples: int | None = None,
    skip_empty: bool = True,
    backend: Any = None,
    channel_names: tuple[str, ...] = (),
) -> tuple[dict[str, Any], Any]:
    """Drive one analyser's time consumer over ``data`` chunk by chunk.

    ``data`` has shape ``(n_traj, n_time, n_channel)``; ``modes`` names the
    channels the consumer reads (its delivered channel labels). ``history`` is
    the number of past samples the runtime hands to a retaining consumer on
    every chunk after the first (``L + 1`` in the planned stream). ``valid_samples``
    shortens the reported stream end, which is how an early stop is simulated:
    the chunks still deliver the prefix up to that sample. ``backend`` selects
    the array backend the samples live on (``NumpyBackend`` by default); a CuPy
    record drives the same driver so the generated-kernel path is exercised
    with the same chunking, history and product extraction as the NumPy path.
    ``channel_names`` labels the delivered channels for a consumer that selects
    them by name (a transformed ``sampled_observable`` stream).
    """
    config = analyser.config
    modes = tuple(range(data.shape[2])) if modes is None else tuple(modes)
    name = str(label or analyser.name)
    consumer = analyser.time_consumer()
    backend = NumpyBackend() if backend is None else backend
    schema = TimeConsumerSchema(
        label=name,
        modes=modes,
        dtype=str(data.dtype),
        n_traj=int(data.shape[0]),
        dt=float(dt),
        t0=float(t0),
        planned_samples=int(data.shape[1]),
        point_index=0,
        statistical_blocks=int(getattr(config, "time_blocks", 1)),
        channel_names=tuple(channel_names),
    )
    state = consumer.prepare(schema, None, backend)
    context = TimeConsumerContext(backend=backend, label=name)
    sequence = 0
    delivered = 0
    previous: tuple[int, int] | None = None
    limit = int(data.shape[1]) if valid_samples is None else int(valid_samples)
    for start, stop in chunking:
        if stop > limit:
            break
        if skip_empty and stop <= start:
            continue
        history_view = None
        if history > 0 and previous is not None and start == previous[1]:
            keep_start = max(0, start - int(history))
            history_view = ChunkHistory(
                samples=data[:, keep_start:start, :],
                modes=modes,
                sample_start=keep_start,
                sample_stop=start,
                t0=float(t0) + keep_start * float(dt),
                dt=float(dt),
            )
        chunk = TimeChunk(
            samples=data[:, start:stop, :],
            modes=modes,
            sample_start=start,
            sample_stop=stop,
            t0=float(t0) + start * float(dt),
            dt=float(dt),
            valid_length=stop - start,
            end=TimeChunkEnd(
                final=stop >= limit,
                steps_completed=stop,
                total_steps=int(data.shape[1]),
                valid_samples=stop,
            ),
            sequence=sequence,
            point_index=0,
            step_range=(start, stop),
            history=history_view,
        )
        sequence += 1
        consumer.consume(chunk, state, context)
        delivered = stop
        previous = (start, stop)
    end = TimeChunkEnd(
        final=True,
        steps_completed=delivered,
        total_steps=int(data.shape[1]),
        valid_samples=delivered,
    )
    products = consumer.finalize(state, end)
    return payload(products, name), state
