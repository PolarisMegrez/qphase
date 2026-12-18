"""Shared helpers for the qphase_sde analyser test suite."""

from __future__ import annotations

from typing import Any

import numpy as np


def product_payload(product: Any) -> dict[str, Any]:
    """Flatten one typed analyser product into its nested payload mapping.

    The product's ``payload_meta`` leaves and every materialized variable are
    merged, then dotted names are re-nested into dicts. Digit-only path
    segments become integer keys, so per-mode tables land under their mode
    index and scalar leaves arrive as Python scalars.
    """
    payload: dict[str, Any] = {}
    values = list(product.attributes.get("payload_meta", {}).items()) + [
        (variable.name, product.handle(variable.name).materialize())
        for variable in product.variables
    ]
    for name, value in values:
        if np.asarray(value).ndim == 0:
            value = np.asarray(value).item()
        target = payload
        parts = name.split(".")
        for part in parts[:-1]:
            key = int(part) if part.isdigit() else part
            target = target.setdefault(key, {})
        target[parts[-1]] = value
    return payload


class StubTimeConsumer:
    """Planning-only time-consumer double.

    It is the *implementation* half of a declared time-streaming contract: the
    planner checks the two halves against each other, so a declaration-only
    double would (correctly) be refused. Every runtime entry point raises, so a
    planning-only test can never accidentally execute it.
    """

    def __init__(self, declaration: Any) -> None:
        self.declaration = declaration

    def capabilities(self) -> Any:
        from qphase_sde.contracts.streaming import TimeConsumerCapabilities

        declaration = self.declaration
        return TimeConsumerCapabilities(
            kind="time_reduction",
            max_lookahead_samples=declaration.max_lookahead_samples,
            max_history_samples=declaration.max_lookahead_samples,
            supports_early_termination=declaration.supports_early_termination,
            state_bytes_per_trajectory=declaration.state_bytes_per_trajectory,
            state_bytes_per_point=declaration.state_bytes_per_point,
            host_state_bytes_per_trajectory=declaration.host_state_bytes_per_trajectory,
            host_state_bytes_per_point=declaration.host_state_bytes_per_point,
            requires_sampling_stride=declaration.sampling_stride,
        )

    def prepare(self, schema: Any, plan: Any, backend: Any) -> Any:  # pragma: no cover
        raise AssertionError("the planner prepared a time consumer")

    def consume(  # pragma: no cover - planning only
        self, chunk: Any, state: Any, context: Any
    ) -> Any:
        raise AssertionError("the planner consumed a time chunk")

    def finalize(self, state: Any, end: Any) -> Any:  # pragma: no cover
        raise AssertionError("the planner finalized a time consumer")

    def checkpoint(self, state: Any) -> Any:  # pragma: no cover
        raise AssertionError("the planner checkpointed a time consumer")

    def restore(  # pragma: no cover - planning only
        self, snapshot: Any, plan: Any, backend: Any
    ) -> Any:
        raise AssertionError("the planner restored a time consumer")
