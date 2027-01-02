"""Native CPU Kessler collection, admission, budgets and attribution."""

import numpy as np
import pytest

from particula import FieldSpec, _cpu_batch, citations, dynamics
from particula.dynamics.bulk.factory import BulkMicrophysicsFactory
from particula.dynamics.bulk.process import BulkMicrophysics
from particula.dynamics.bulk.strategy import KesslerStrategy
from particula.dynamics.dilution import DilutionStrategy
from particula.dynamics.particle_process import Dilution
from particula.execution import Backend, CPUExecutionContext
from particula.execution.cpu_simulation import CPUSimulation
from particula.runnable import RunnableABC, RunnableSequence
from particula.tests.bulk_cpu_batch_test import (
    _snapshot,
    _state,
    _Transfer,
    _unchanged,
)
from particula.tests.cpu_batch_test import state as ordinary_state

CLOUD = ("mass", "cloud")
RAIN = ("mass", "rain")
RULES = ("wrf461", "forward_euler")


def _sample(cloud=(0.003, 0.0009), rain=(0.0005, 1e-40)):
    state = _state()
    state.particles.values[CLOUD][:] = cloud
    state.particles.values[RAIN][:] = rain
    state.fields.add(FieldSpec("lab.age", ("box",), "s"))
    return state


def _collection(rule="wrf461"):
    scheme = BulkMicrophysicsFactory().get_strategy(
        "kessler1969", {"integration": rule}
    )
    return BulkMicrophysics(strategy=scheme)


def _group(process):
    sequence = RunnableSequence()
    sequence.add_process(process)
    return sequence


def test_contract():
    """Admit only mass collection using the exact supported strategy."""
    process = _collection()
    assert not hasattr(dynamics, "BulkMicrophysics")
    assert isinstance(process, RunnableABC)
    assert process._namespace == "bulk.kessler1969"
    assert process._bulk_layout == _sample().particles.layout
    assert process.required_fields == process.writes == (CLOUD, RAIN)
    assert process.active_processes == ("autoconversion", "accretion")
    assert process.supported_backends == ("numpy_cpu",)
    assert not process.supports_restart
    assert process._writer_fields(_sample()) == (
        "particles.values.mass.cloud",
        "particles.values.mass.rain",
    )

    class Other(KesslerStrategy):
        pass

    for scheme in (Other(), object(), "kessler1969"):
        with pytest.raises(TypeError, match="KesslerStrategy"):
            BulkMicrophysics(strategy=scheme)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("boxes", [1, 2])
def test_native_rates_and_finite_transfer(rule, boxes):
    """Use pinned WRF values and a tiny-seed case with no absolute floor."""
    process = _collection(rule)
    state = _sample()
    if boxes == 1:
        state = _cpu_batch.box_view(state, 0)
    p, g, e, fields = (
        state.particles,
        state.gas,
        state.environment,
        state.fields,
    )
    storage = _cpu_batch.arrays(state)
    before = _snapshot(state)
    qc, qr = p.values[CLOUD].copy(), p.values[RAIN].copy()
    # Independent decimal fixture from module_mp_kessler.F lines 205-207
    # (see kessler_test). For the tiny seed 1 + b dt rounds to one.
    production = np.array([2e-6 + 8.533804498108235e-6, 1.98e-38])[:boxes]
    increment = 60 * production
    if rule == "wrf461":
        increment[0] = 5.398831284808428e-4
    rates = process.rate(state)
    assert tuple(rates) == (CLOUD, RAIN)
    for key, sign in ((CLOUD, -1), (RAIN, 1)):
        assert rates[key].shape == (boxes,) and rates[key].dtype == np.float64
        np.testing.assert_allclose(
            rates[key], sign * production, rtol=2e-15, atol=0
        )
        rates[key].fill(1)
    _unchanged(state, before)
    assert process.execute(state, 60) is state
    assert state.particles is p and state.gas is g
    assert state.environment is e and state.fields is fields
    assert tuple(p.values) == (CLOUD, RAIN)
    assert g.name == ["inert", "water"]
    for key, array in _cpu_batch.arrays(state).items():
        assert array is storage[key]
        if key not in process._writer_fields(state):
            np.testing.assert_array_equal(array, before[key])
    np.testing.assert_allclose(
        p.values[CLOUD], qc - increment, rtol=2e-15, atol=0
    )
    np.testing.assert_allclose(
        p.values[RAIN], qr + increment, rtol=2e-15, atol=0
    )
    total = p.values[CLOUD] + p.values[RAIN]
    np.testing.assert_allclose(total, qc + qr, rtol=3e-16, atol=0)
    np.testing.assert_allclose(
        total * p.dry_air_mass, (qc + qr) * p.dry_air_mass, rtol=4e-16, atol=0
    )


@pytest.mark.parametrize("rule", RULES)
def test_threshold_and_dry_boxes(rule):
    """Only excess cloud initiates rain from an exactly rain-free box."""
    process = _collection(rule)
    for cloud in ((0, np.nextafter(0.001, 0)), (0.001, np.nextafter(0.001, 1))):
        state = _sample(cloud, (0, 0))
        excess = np.maximum(np.array(cloud) - 0.001, 0)
        np.testing.assert_array_equal(process.rate(state)[RAIN], excess / 1000)
        process.execute(state, 100)
        np.testing.assert_array_equal(state.particles.values[RAIN], excess / 10)


@pytest.mark.parametrize("rule", RULES)
def test_nested_sequence_trajectory(rule):
    """Recompute each substep on the last accepted state in both boxes."""
    process = _collection(rule)
    direct, grouped = _sample(), _sample()
    context = CPUExecutionContext(17, ("west", "east"))
    initial = context._checkpoint()
    sequence = _group(_group(process))
    assert (
        sequence.execute(grouped, 120, sub_steps=4, context=context) is grouped
    )
    assert context._checkpoint() == initial
    process.execute(direct, 120, sub_steps=4)
    _unchanged(grouped, _snapshot(direct))
    for box, (cloud, rain) in enumerate(((0.003, 0.0005), (0.0009, 1e-40))):
        for _ in range(4):
            frequency = 2.2 * rain**0.875
            moved = 30 * (max(0, cloud - 0.001) / 1000 + frequency * cloud)
            if rule == "wrf461":
                moved /= 1 + 30 * frequency
            cloud -= moved
            rain += moved
        for key, expected in ((CLOUD, cloud), (RAIN, rain)):
            assert grouped.particles.values[key][box] == pytest.approx(
                expected, rel=3e-15, abs=0
            )


@pytest.mark.parametrize("nested", [False, True])
def test_sequence_preflight(nested):
    """Reject unsupported physics anywhere in the flattened order."""
    process = _collection()
    state = _sample()
    before = _snapshot(state)
    slot = Dilution(DilutionStrategy(0.1))
    for other, error, message in (
        (process, ValueError, "duplicate bulk collection"),
        (_collection("forward_euler"), ValueError, "duplicate bulk collection"),
        (slot, NotImplementedError, "bulk_moment"),
        (_Transfer(state.particles.layout), NotImplementedError, "sequence"),
        (_Transfer(_state("sb2001").particles.layout), ValueError, "layout"),
    ):
        for first, last in ((process, other), (other, process)):
            sequence = first | (_group(last) if nested else last)
            with pytest.raises(error, match=message):
                sequence.execute(state, 1)
            _unchanged(state, before)
    ordinary = ordinary_state()
    initial = _snapshot(ordinary)
    with pytest.raises(ValueError, match="bulk_moment"):
        (slot | _group(process)).execute(ordinary, 1)
    _unchanged(ordinary, initial)


@pytest.mark.parametrize(
    "state_factory", [ordinary_state, lambda: _state("sb2001")]
)
def test_incompatible_population(state_factory):
    """An incompatible layout rejects even a zero-duration update."""
    state = state_factory()
    before = _snapshot(state)
    process = _collection()
    for operation in (process.rate, lambda s: process.execute(s, 0)):
        with pytest.raises(ValueError, match="bulk_moment|layout"):
            operation(state)
        _unchanged(state, before)


def test_unsupported_owners():
    """Reject persistent execution and prepared backends before upload."""
    state = _sample()
    before = _snapshot(state)
    for process in (_collection(), _group(_collection())):
        for backend in (Backend.CPU, Backend.WARP):
            with pytest.raises(NotImplementedError, match="bulk_moment"):
                process.prepare(
                    state, time_step=1, backend=backend, device="cpu"
                )
            with pytest.raises(NotImplementedError, match="bulk_moment"):
                process.resume(None, backend=backend)
        with pytest.raises(NotImplementedError, match="bulk_moment"):
            process.prepare(ordinary_state(), time_step=1)
        with pytest.raises(NotImplementedError, match="bulk_moment"):
            CPUSimulation(state, process, time_step=1)
    _unchanged(state, before)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("query", ["rate", "execute"])
def test_capture(rule, query):
    """Cite the continuous law for queries and Euler, the map for WRF."""
    process = _collection(rule)
    state, control = _sample(), _sample()

    def evaluate(sample):
        if query == "rate":
            return process.rate(sample)
        return process.execute(sample, 60).particles.values

    expected = evaluate(control)
    with citations.collect() as run:
        actual = evaluate(state)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    scope = "bulk.kessler.continuous"
    if query == "execute" and rule == "wrf461":
        scope = "bulk.kessler.wrf461"
    report = run.cite()
    assert report.snapshots()[0].data()["observed"] == [scope]
    assert len(report.data()["works"]["Kessler1969WarmRain"]["uses"]) == 1


@pytest.mark.parametrize("rule", RULES)
def test_late_box_failure(rule):
    """Discard provisional numbers and citations on failed calls and no-ops."""
    process = _collection(rule)
    state = _sample((0.0011, 0.003), (0, 0))
    before = _snapshot(state)
    with citations.collect() as run:
        process.execute(state, 0)
        with pytest.raises(ValueError, match="cloud water"):
            process.execute(state, 2000)
        with pytest.raises(FloatingPointError):
            huge = np.finfo(float).max
            process.rate(_sample((0.002, huge), (0.0, huge)))
    assert not run.cite().snapshots()
    _unchanged(state, before)


@pytest.mark.parametrize("grouped", [False, True])
def test_second_substep_overdraw(grouped):
    """New rain makes Euler exceed the second donor after one valid step."""
    process = _collection("forward_euler")
    state = _sample((0.0011, 0.003), (0, 0))
    runner = _group(process) if grouped else process
    with pytest.raises(ValueError, match="cloud water"):
        runner.execute(state, 1000, sub_steps=2)
    np.testing.assert_allclose(
        state.particles.values[CLOUD], [0.00105, 0.002], rtol=2e-15, atol=0
    )
    np.testing.assert_allclose(
        state.particles.values[RAIN], [0.00005, 0.001], rtol=2e-15, atol=0
    )


@pytest.mark.parametrize("hook", ["_rate_box", "_execute_box"])
def test_replaced_hooks_cannot_credit_discarded_work(monkeypatch, hook):
    """An incidental native calculation cannot qualify a custom result."""
    process = _collection()
    state = _sample()
    original = _snapshot(state)

    def discard(self, view, *args, **kwargs):
        if hook == "_rate_box":
            self.strategy.rate(view.particles)
            return {CLOUD: 0, RAIN: 0}
        self.strategy.transfer(view.particles, 1)
        return view

    monkeypatch.setattr(BulkMicrophysics, hook, discard)
    with citations.collect() as run:
        if hook == "_rate_box":
            np.testing.assert_array_equal(process.rate(state)[RAIN], [0, 0])
        else:
            process.execute(state, 1)
    assert not run.cite().snapshots()
    _unchanged(state, original)
