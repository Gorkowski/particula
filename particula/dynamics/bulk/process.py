"""Direct NumPy CPU collection of cloud water into rain.

See particula.dynamics.bulk.kessler for the WRF v4.6.1 equations and limits.
"""

from dataclasses import dataclass

import numpy as np

from particula.aerosol import Aerosol
from particula.dynamics.bulk.strategy import KesslerStrategy
from particula.particles.bulk_particle_data import BulkLayout, BulkParticleData
from particula.runnable import RunnableABC


@dataclass(frozen=True)
class BulkMicrophysics(RunnableABC):
    """Apply one closed-box Kessler collection step on the NumPy CPU.

    Args:
        strategy: A KesslerStrategy for the mass-only kessler1969 layout.

    Both autoconversion and accretion use the initial cloud and rain masses
    in each box. This is the sole supported physics leaf in a bulk sequence.
    No number, gas, heat or geometry updates, preparation or restart.

    ``rate(aerosol)`` returns detached float64 vectors of shape (B,) keyed
    by ("mass", "cloud") and ("mass", "rain") in kg/kg dry air/s.
    ``execute(aerosol, time_step, sub_steps)`` applies the selected finite
    transfer over each subinterval in seconds. A donor overdraw raises
    ValueError before any box in that substep commits. Earlier successful
    substeps remain in the supplied aerosol.
    """

    strategy: KesslerStrategy
    _namespace = "bulk.kessler1969"
    _bulk_layout = BulkLayout.for_profile(KesslerStrategy.profile_id)
    required_fields = KesslerStrategy.required_fields
    writes = KesslerStrategy.writes
    active_processes = KesslerStrategy.active_processes
    supported_backends = ("numpy_cpu",)
    supports_restart = False

    def __post_init__(self) -> None:
        """Require the exact scheme supported by the CPU adapter."""
        if type(self.strategy) is not KesslerStrategy:
            raise TypeError("BulkMicrophysics requires a KesslerStrategy")

    def _writer_fields(self, aerosol):
        return tuple(
            f"particles.values.{field}.{category}"
            for field, category in self.writes
        )

    def _rate_box(self, aerosol: Aerosol[BulkParticleData]):
        rates = self.strategy.rate(aerosol.particles)
        return {key: rate[0] for key, rate in rates.items()}

    def _execute_box(
        self, aerosol: Aerosol[BulkParticleData], time_step: float, sub_steps=1
    ) -> Aerosol[BulkParticleData]:
        particles = aerosol.particles
        changes = self.strategy.transfer(particles, time_step)
        for key, change in changes.items():
            target = particles.values[key]
            np.add(target, change, out=target)
        return aerosol


# Direct method reports apply only to the original calculation and hooks.
_RATE_HOOKS = {
    name: getattr(BulkMicrophysics, name)
    for name in ("rate", "_rate_box", "_box_worker")
}
_STEP_HOOKS = {
    name: getattr(BulkMicrophysics, name)
    for name in (
        "execute",
        "_execute_box",
        "_advance_box",
        "_box_worker",
        "_publish_batch",
    )
}
_STRATEGY_RATE = KesslerStrategy.rate
_STRATEGY_TRANSFER = KesslerStrategy.transfer


def _validate_collection_order(processes):
    """Admit a single collection leaf after flattening all nested groups."""
    collection = [p for p in processes if isinstance(p, BulkMicrophysics)]
    if not collection:
        return  # Independent extension hooks keep their own contracts.
    if len(collection) > 1:
        raise ValueError(
            "duplicate bulk collection (autoconversion, accretion)"
        )
    if len(processes) != 1 or type(collection[0]) is not BulkMicrophysics:
        raise NotImplementedError("unsupported bulk collection sequence")
