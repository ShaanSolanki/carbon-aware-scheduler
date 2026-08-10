"""The workload trace (T6.1).

Two properties carry the evaluation:

1. **It regenerates identically.** Every number in the results chapter is derived from this
   file, so a trace that drifted between runs would make each of them unreproducible — and
   the drift would be invisible, because the numbers would still look plausible.
2. **It is not built to flatter the scheduler.** The saving comes entirely from jobs with
   slack, so a trace quietly weighted towards flexible work would manufacture a good
   result. The assertions below pin the properties that stop that: tight-slack jobs are
   well represented, and the least flexible class is the largest.

The second kind of test is unusual and worth keeping. It does not check that the code
works; it checks that the *experiment* is honest, which is the thing a viva actually
probes.
"""

from datetime import UTC, datetime, timedelta

import pytest

from cas.eval.trace import CLASSES, DEFAULT_START, SEED, generate, summarise


@pytest.fixture(scope="module")
def jobs():
    return generate(start=DEFAULT_START, days=7, jobs_per_day=120)


class TestItIsReproducible:
    def test_the_same_seed_gives_the_same_trace(self):
        first = generate(start=DEFAULT_START, days=2, jobs_per_day=20, seed=SEED)
        second = generate(start=DEFAULT_START, days=2, jobs_per_day=20, seed=SEED)

        assert first == second

    def test_a_different_seed_gives_a_different_trace(self):
        """Otherwise the seed is decorative and the sensitivity runs would be identical."""
        first = generate(start=DEFAULT_START, days=2, jobs_per_day=20, seed=SEED)
        second = generate(start=DEFAULT_START, days=2, jobs_per_day=20, seed=SEED + 1)

        assert first != second

    def test_a_naive_start_is_refused(self):
        """A trace anchored to an ambiguous instant would shift by hours against the grid
        curve depending on where it was generated (ARCHITECTURE §4)."""
        with pytest.raises(ValueError, match="timezone-aware"):
            generate(start=datetime(2026, 6, 1), days=1, jobs_per_day=5)  # noqa: DTZ001


class TestItArrivesLikeRealWork:
    def test_submissions_cluster_in_working_hours(self, jobs):
        """The premise of the project, asserted rather than assumed.

        If this ever came out near 0.5 the trace would be uniform across the clock, half
        the jobs would already arrive in clean periods, and the evaluation would be
        measuring something other than what the system is for.
        """
        assert summarise(jobs)["daytime_share"] > 0.7

    def test_arrivals_are_ordered(self, jobs):
        """A scheduler sees jobs in arrival order; the trace has to be in it."""
        stamps = [job.submitted_at for job in jobs]

        assert stamps == sorted(stamps)

    def test_weekends_are_quieter_but_not_empty(self, jobs):
        weekday = sum(1 for j in jobs if datetime.fromisoformat(j.submitted_at).weekday() < 5)
        weekend = len(jobs) - weekday

        assert weekend > 0
        # Per-day rate, since there are five weekdays and two weekend days.
        assert (weekend / 2) < (weekday / 5)


class TestItIsNotRiggedInTheSchedulersFavour:
    def test_a_quarter_of_jobs_have_little_slack(self, jobs):
        """The saving comes from flexible jobs. A trace where everything was flexible would
        manufacture a headline number, so the inflexible quarter is pinned here."""
        slack = sorted(job.slack_h for job in jobs)

        assert slack[len(slack) // 4] < 2.0

    def test_the_least_flexible_class_is_the_largest(self, jobs):
        """CI is short, numerous and nearly interactive — the class the scheduler can do
        least for. It is the biggest share on purpose."""
        counts = summarise(jobs)["by_class"]

        assert max(counts, key=lambda name: counts[name]) == "ci"

    def test_every_class_states_why_it_is_included(self):
        """The trace README is generated from these, and an undocumented assumption in an
        evaluation is one nobody can challenge."""
        assert all(len(spec.why) > 40 for spec in CLASSES)

    def test_deadlines_always_leave_room_for_the_job(self, jobs):
        """Slack is measured from the *end* of the run, so no trace job is impossible.

        Admission would refuse an impossible job, which is correct behaviour but would
        silently shrink the workload both arms actually see — and differently, if it
        interacted with capacity.
        """
        for job in jobs:
            submitted = datetime.fromisoformat(job.submitted_at)
            deadline = datetime.fromisoformat(job.deadline)
            assert deadline - submitted >= timedelta(seconds=job.duration_est_s)


class TestTheSummary:
    def test_it_reports_the_slack_distribution(self, jobs):
        slack = summarise(jobs)["slack_h"]

        assert slack["min"] <= slack["median"] <= slack["max"]
        assert set(slack) == {"min", "p25", "median", "p75", "max", "mean"}

    def test_all_start_times_are_utc(self, jobs):
        assert all(datetime.fromisoformat(job.submitted_at).tzinfo == UTC for job in jobs[:50])
