"""qphase_sde: Public Contracts (2.0)
---------------------------------------------------------
Public protocol, quantity and capability contracts of the SDE resource
package. This package contains declarations only: it must never import
concrete plugins, models, backends or runtime helpers.

Public API
----------
quantities
    SDE quantities, frequency orientation and product schema templates.
bundle
    SDEDataBundle contract and provenance.
analyser
    The 2.0 analyser contract (capabilities, workspace, work estimate).
reducer
    The unified reducer lifecycle.
streaming
    The time-chunk consumer contract and its declaration/implementation check.
reduction
    The optional reduction description of a time reduction (what is reduced,
    in which precision, over which grid, by which selected implementation).
peaks
    Peak candidate, fit-parameter and path contracts.
coherence
    Coherence-frequency estimate contracts.
tasks
    Frozen SDE engine task profiles (approved design, Phase 2 enforcement).
snapshot
    Portability boundary of an SDE snapshot (host materialization + core rules).
"""

from . import (
    analyser,
    bundle,
    coherence,
    peaks,
    quantities,
    reducer,
    reduction,
    snapshot,
    streaming,
    tasks,
)

__all__ = [
    "analyser",
    "bundle",
    "coherence",
    "peaks",
    "quantities",
    "reducer",
    "reduction",
    "snapshot",
    "streaming",
    "tasks",
]
