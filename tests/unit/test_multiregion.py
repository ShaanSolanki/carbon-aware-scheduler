"""Multi-region placement and transfer cost (T4.1).

The DoD names three things, and all three are the same worry from different sides: that a
multi-region scheduler will relocate work because the destination *looks* cleaner, without
paying for the move.

1. A case where relocation genuinely wins.
2. A case where the transfer cost correctly kills it.
3. With the flag off, Phase 3's behaviour is untouched.

The second is the one that matters. Any scheduler can find a cleaner grid; the contribution
is only real if it can also decline.
"""

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from ortools.sat.python import cp_model

from cas.core.settings import SchedulerSettings
from cas.schedule.multiregion import (
    MultiRegionModel,
    RegionState,
    build_multi_region_model,
)
from cas.schedule.slots import SlotGrid
from cas.schedule.solver import Capacity, SolverJob
from cas.schedule.transfer import (
    DEFAULT_KWH_PER_GB,
    relocation_is_worthwhile,
    transfer_gco2,
    transfer_hours,
)

ORIGIN = datetime(2026, 7, 1, tzinfo=UTC)
ROOMY = Capacity(cores=64, mem_gb=256)

#: Home is uniformly dirty, away is uniformly clean. A flat curve per region isolates the
#: relocation decision from the choice of slot, which is what these tests are about.
DIRTY = 400.0
CLEAN = 100.0


def at(hours: float) -> datetime:
    return ORIGIN + timedelta(hours=hours)


def job(
    *,
    deadline: datetime,
    duration_h: float = 1.0,
    energy_kwh: float = 1.0,
    home: str = "UK",
    flexible: bool = True,
    input_data_gb: float = 0.0,
    cpu_cores: float = 1.0,
    mem_gb: float = 1.0,
) -> SolverJob:
    return SolverJob(
        job_id=uuid4(),
        release=ORIGIN,
        deadline=deadline,
        duration_h=duration_h,
        cpu_cores=cpu_cores,
        mem_gb=mem_gb,
        energy_kwh=energy_kwh,
        home_region=home,
        region_flexible=flexible,
        input_data_gb=input_data_gb,
    )


def two_regions(
    *, slots: int = 12, home_intensity: float = DIRTY, away_intensity: float = CLEAN
) -> dict[str, RegionState]:
    return {
        "UK": RegionState(
            code="UK",
            capacity=ROOMY,
            intensity=dict.fromkeys(range(slots), home_intensity),
            current_intensity=home_intensity,
        ),
        "FR": RegionState(
            code="FR",
            capacity=ROOMY,
            intensity=dict.fromkeys(range(slots), away_intensity),
            current_intensity=away_intensity,
        ),
    }


def solve(built: MultiRegionModel) -> dict[UUID, tuple[int, str]]:
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    status = solver.solve(built.model)
    assert status == cp_model.OPTIMAL, solver.status_name(status)
    return {
        job_id: placement
        for job_id, slots in built.variables.items()
        for placement, var in slots.items()
        if solver.value(var)
    }


class TestTransferMaths:
    def test_hours_convert_gigabytes_to_gigabits(self):
        """The factor of 8 — easiest mistake here, hardest to notice.

        100 GB is 800 Gb; at 1 Gbps that is 800 seconds, or 0.2222 hours. Forgetting the
        conversion gives 0.0278 h, which is still a plausible-looking number.
        """
        result = transfer_hours(input_data_gb=100.0, bandwidth_gbps=1.0)

        assert result == pytest.approx(800 / 3600)
        assert result != pytest.approx(100 / 1.0 / 3600)

    def test_more_bandwidth_means_less_time(self):
        slow = transfer_hours(input_data_gb=100.0, bandwidth_gbps=1.0)
        fast = transfer_hours(input_data_gb=100.0, bandwidth_gbps=10.0)

        assert fast == pytest.approx(slow / 10)

    def test_no_data_means_no_transfer_time(self):
        assert transfer_hours(input_data_gb=0.0, bandwidth_gbps=1.0) == 0.0

    def test_emissions_are_data_times_energy_times_intensity(self):
        # 100 GB * 0.06 kWh/GB * 400 gCO2/kWh = 2400 gCO2eq.
        result = transfer_gco2(input_data_gb=100.0, source_intensity=400.0)

        assert result == pytest.approx(2400.0)
        assert DEFAULT_KWH_PER_GB == 0.06

    def test_a_corrupt_intensity_cannot_make_a_transfer_look_free(self):
        """T3.9 found this class of bug in the forecast path; the same rule applies here.

        A NaN slipping through would price the move at NaN, and CP-SAT would then be
        comparing a real cost against a meaningless one.
        """
        with pytest.raises(ValueError, match="finite"):
            transfer_gco2(input_data_gb=10.0, source_intensity=float("nan"))
        with pytest.raises(ValueError, match="finite"):
            transfer_gco2(input_data_gb=10.0, source_intensity=-5.0)

    def test_zero_bandwidth_is_refused(self):
        # It would be an infinite transfer time, which silently prunes every away slot and
        # looks exactly like "relocation was never worth it".
        with pytest.raises(ValueError, match="must be positive"):
            transfer_hours(input_data_gb=1.0, bandwidth_gbps=0.0)

    def test_a_tie_does_not_relocate(self):
        """Moving data for zero benefit spends bandwidth and adds a failure mode."""
        assert not relocation_is_worthwhile(
            home_gco2=100.0, away_gco2=90.0, transfer_cost_gco2=10.0
        )
        assert relocation_is_worthwhile(home_gco2=100.0, away_gco2=90.0, transfer_cost_gco2=9.9)


class TestRelocationWins:
    """DoD case 1: the move genuinely pays for itself."""

    def test_a_small_job_moves_to_the_clean_region(self):
        """1 kWh at home costs 400 gCO2eq, abroad 100. The job carries 1 GB, so the move
        costs 1 * 0.06 * 400 = 24. 100 + 24 = 124 < 400, so it goes."""
        mover = job(deadline=at(12), input_data_gb=1.0)

        built = build_multi_region_model(
            jobs=[mover], regions=two_regions(), grid=SlotGrid(origin=ORIGIN, count=12)
        )
        chosen = solve(built)

        assert chosen[mover.job_id][1] == "FR"
        assert built.transfer_costs[mover.job_id]["FR"] == pytest.approx(24.0)
        assert built.transfer_costs[mover.job_id]["UK"] == 0.0

    def test_the_objective_includes_the_transfer_cost(self):
        # The plan's cost must be 100 (run abroad) + 24 (move), not 100.
        mover = job(deadline=at(12), input_data_gb=1.0)
        built = build_multi_region_model(
            jobs=[mover], regions=two_regions(), grid=SlotGrid(origin=ORIGIN, count=12)
        )

        chosen = solve(built)

        assert built.costs[mover.job_id][chosen[mover.job_id]] == pytest.approx(124.0)


class TestTransferCostKillsIt:
    """DoD case 2, and the one that makes the feature honest."""

    def test_a_data_heavy_job_stays_home(self):
        """Same 300 gCO2eq of running saved, but 500 GB to move.

        500 * 0.06 * 400 = 12,000 gCO2eq of transfer against a 300 gCO2eq saving. The move
        is forty times worse than staying, and the model must see that.
        """
        heavy = job(deadline=at(12), input_data_gb=500.0)

        built = build_multi_region_model(
            jobs=[heavy], regions=two_regions(), grid=SlotGrid(origin=ORIGIN, count=12)
        )
        chosen = solve(built)

        assert chosen[heavy.job_id][1] == "UK"
        assert built.transfer_costs[heavy.job_id]["FR"] == pytest.approx(12000.0)

    def test_the_break_even_point_is_where_the_arithmetic_says(self):
        """Saving is 300 gCO2eq. Transfer is data * 0.06 * 400 = 24 per GB.

        So 12.5 GB is exactly break-even. Below it the move wins, above it loses — and a
        tie stays home.
        """
        light = job(deadline=at(12), input_data_gb=12.0)
        heavy = job(deadline=at(12), input_data_gb=13.0)
        grid = SlotGrid(origin=ORIGIN, count=12)

        light_choice = solve(
            build_multi_region_model(jobs=[light], regions=two_regions(), grid=grid)
        )
        heavy_choice = solve(
            build_multi_region_model(jobs=[heavy], regions=two_regions(), grid=grid)
        )

        assert light_choice[light.job_id][1] == "FR"
        assert heavy_choice[heavy.job_id][1] == "UK"

    def test_transfer_time_can_push_a_job_past_its_deadline(self):
        """The other way a move gets rejected: it does not fit in time.

        45,000 GB at 1 Gbps takes 100 hours. The job is due in 12, so no away slot
        survives pruning at all — the destination is unreachable regardless of how clean
        it is.
        """
        slow = job(deadline=at(12), input_data_gb=45_000.0)

        built = build_multi_region_model(
            jobs=[slow], regions=two_regions(), grid=SlotGrid(origin=ORIGIN, count=12)
        )

        assert all(code == "UK" for _, code in built.variables[slow.job_id])

    def test_a_dirtier_destination_is_never_chosen(self):
        # The obvious case, asserted so a sign error in the objective cannot pass.
        regions = two_regions(home_intensity=CLEAN, away_intensity=DIRTY)
        homebody = job(deadline=at(12), input_data_gb=1.0)

        built = build_multi_region_model(
            jobs=[homebody], regions=regions, grid=SlotGrid(origin=ORIGIN, count=12)
        )

        assert solve(built)[homebody.job_id][1] == "UK"


class TestOptIn:
    def test_an_inflexible_job_gets_no_foreign_variables(self):
        """Relocation is opt-in, and the enforcement is structural.

        The variables do not exist, so the solver cannot reach a placement the owner never
        authorised — even if that placement would be far cleaner. Moving someone's data
        across a border is not a decision a scheduler makes on its own.
        """
        pinned = job(deadline=at(12), flexible=False, input_data_gb=1.0)

        built = build_multi_region_model(
            jobs=[pinned], regions=two_regions(), grid=SlotGrid(origin=ORIGIN, count=12)
        )

        assert {code for _, code in built.variables[pinned.job_id]} == {"UK"}
        assert solve(built)[pinned.job_id][1] == "UK"

    def test_an_unknown_home_region_is_refused(self):
        # Silently defaulting would place the job somewhere nobody chose.
        stray = job(deadline=at(12), home="XX")

        with pytest.raises(ValueError, match="not among the configured regions"):
            build_multi_region_model(
                jobs=[stray], regions=two_regions(), grid=SlotGrid(origin=ORIGIN, count=12)
            )


class TestCapacityIsPerRegion:
    def test_a_relocated_job_consumes_nothing_at_home(self):
        """Each region has its own cluster.

        One global pool would let the solver relocate work to escape a capacity limit that
        still applies — which looks like a carbon win and is a scheduling error.
        """
        regions = {
            "UK": RegionState(
                code="UK",
                capacity=Capacity(cores=1, mem_gb=8),
                intensity=dict.fromkeys(range(12), DIRTY),
                current_intensity=DIRTY,
            ),
            "FR": RegionState(
                code="FR",
                capacity=Capacity(cores=1, mem_gb=8),
                intensity=dict.fromkeys(range(12), CLEAN),
                current_intensity=CLEAN,
            ),
        }
        # Two 1-core jobs, one core per region, both released and due together with only
        # one feasible slot each. They can only both run if they run in different regions.
        first = job(deadline=at(1), input_data_gb=0.0)
        second = job(deadline=at(1), input_data_gb=0.0)

        built = build_multi_region_model(
            jobs=[first, second], regions=regions, grid=SlotGrid(origin=ORIGIN, count=12)
        )
        chosen = solve(built)

        assert {chosen[first.job_id][1], chosen[second.job_id][1]} == {"UK", "FR"}

    def test_capacity_is_charged_for_the_transfer_window_too(self):
        """Conservative on purpose.

        Modelling the machine as free while its input is still arriving would let the
        cluster be oversubscribed by exactly the transfer time.
        """
        # 4500 GB is 10 hours of transfer, so a 1h job started at slot 0 occupies 11
        # slots abroad rather than 1.
        big = job(deadline=at(24), input_data_gb=4500.0)
        grid = SlotGrid(origin=ORIGIN, count=24)
        regions = two_regions(slots=24)

        built = build_multi_region_model(jobs=[big], regions=regions, grid=grid)

        assert transfer_hours(input_data_gb=4500.0, bandwidth_gbps=1.0) == pytest.approx(10.0)
        # Only starts that leave room for 10h transfer + 1h run before the deadline.
        away_starts = sorted(index for index, code in built.variables[big.job_id] if code == "FR")
        assert max(away_starts) == 13  # 13 + 11 = 24, exactly the horizon


class TestFlagOffIsUntouched:
    """DoD case 3: Phase 3's behaviour must be exactly as it was."""

    def test_multi_region_is_off_by_default(self):
        assert SchedulerSettings().enable_multi_region is False

    def test_the_single_region_builder_is_a_different_function(self):
        """The guarantee is structural, not a test that happens to pass.

        Adding a degenerate region dimension to `build_model` would make the flag-off path
        identical only until someone perturbs CP-SAT's variable ordering — and among
        equal-cost optima a different ordering picks a different plan. Routing to a
        separate builder means flag-off *is* the Phase 3 code.
        """
        from cas.schedule import solver

        tree = ast.parse(Path("src/cas/schedule/solver.py").read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)

        assert hasattr(solver, "build_model")
        # The dependency points one way only: multiregion imports solver, never the
        # reverse. Checked on imports rather than on text, so a mention in a comment does
        # not fail it and a lazy import inside a function does.
        assert "cas.schedule.multiregion" not in imported
        assert "cas.schedule.transfer" not in imported

    def test_the_single_region_model_still_produces_the_phase_3_answer(self):
        """The T3.3 scenario, re-asserted here so a T4.1 refactor cannot quietly move it."""
        from cas.schedule.solver import build_model

        grid = SlotGrid(origin=ORIGIN, count=6)
        intensity = {0: 300.0, 1: 300.0, 2: 300.0, 3: 100.0, 4: 300.0, 5: 300.0}
        single = SolverJob(
            job_id=uuid4(),
            release=ORIGIN,
            deadline=at(6),
            duration_h=1.0,
            cpu_cores=1.0,
            mem_gb=1.0,
            energy_kwh=1.0,
        )

        built = build_model(jobs=[single], intensity=intensity, capacity=ROOMY, grid=grid)
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        assert solver.solve(built.model) == cp_model.OPTIMAL
        assert solver.objective_value == 100.0 * built.scale

    def test_the_new_solverjob_fields_default_to_single_region_behaviour(self):
        """Existing callers construct `SolverJob` without the T4.1 fields.

        If `region_flexible` defaulted to True, every job in the system would silently
        become relocatable the moment multi-region was switched on.
        """
        plain = SolverJob(
            job_id=uuid4(),
            release=ORIGIN,
            deadline=at(6),
            duration_h=1.0,
            cpu_cores=1.0,
            mem_gb=1.0,
            energy_kwh=1.0,
        )

        assert plain.region_flexible is False
        assert plain.input_data_gb == 0.0
        assert plain.home_region == ""
