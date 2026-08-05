"""Seasonal profile lookup and slot filling (T1.6).

Pure logic, no DB. What matters here is the two properties the fallback must never
lose: **every value it produces is flagged estimated**, and **a bucket it has no
history for is omitted rather than invented**.
"""

from datetime import UTC, datetime, timedelta

import pytest

from cas.data.profile import WEEKDAY, WEEKEND, ProfilePoint, SeasonalProfile, day_type_of


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[arg-type]  # positional y/m/d/h


def profile(*points: tuple[int, str, int, float], region: str = "UK") -> SeasonalProfile:
    return SeasonalProfile(
        region=region,
        points={
            (month, day_type, hour): ProfilePoint(
                month=month,
                day_type=day_type,
                hour=hour,
                mean_gco2_kwh=mean,
                sample_count=10,
            )
            for month, day_type, hour, mean in points
        },
        built_from_estimated=False,
    )


class TestDayType:
    @pytest.mark.parametrize(
        ("day", "expected"),
        [
            (utc(2026, 7, 6), WEEKDAY),  # Monday
            (utc(2026, 7, 10), WEEKDAY),  # Friday
            (utc(2026, 7, 11), WEEKEND),  # Saturday
            (utc(2026, 7, 12), WEEKEND),  # Sunday
        ],
    )
    def test_the_week_splits_five_two(self, day: datetime, expected: str):
        assert day_type_of(day) == expected

    def test_holidays_are_not_a_separate_class(self):
        # A documented limitation, not an oversight: a UK bank holiday behaves like
        # a weekend on the grid, and misclassifying eight days a year costs less
        # than thinning every bucket to make room for a third class.
        boxing_day = utc(2026, 12, 25)  # a Friday
        assert day_type_of(boxing_day) == WEEKDAY


class TestLookup:
    def test_a_known_bucket_returns_its_mean(self):
        p = profile((7, WEEKDAY, 14, 210.0))

        assert p.value_at(utc(2026, 7, 6, 14)) == 210.0

    def test_an_unknown_bucket_returns_none(self):
        """None, not a region-wide average.

        "We have never seen a February weekend here" is a fact about coverage.
        Substituting an average would turn it into a confident number.
        """
        p = profile((7, WEEKDAY, 14, 210.0))

        assert p.value_at(utc(2026, 2, 14, 14)) is None  # a February Saturday

    def test_the_bucket_key_is_month_day_type_and_hour(self):
        # Same hour, different day type — must not collide.
        p = profile((7, WEEKDAY, 14, 210.0), (7, WEEKEND, 14, 90.0))

        assert p.value_at(utc(2026, 7, 6, 14)) == 210.0  # Monday
        assert p.value_at(utc(2026, 7, 11, 14)) == 90.0  # Saturday

    def test_an_empty_profile_is_falsey(self):
        # So the provider can say "there is no fallback tier" rather than
        # discovering it slot by slot.
        assert not SeasonalProfile(region="UK", points={}, built_from_estimated=False)


class TestFilling:
    def test_every_filled_slot_is_flagged_estimated(self):
        """The property that keeps a fallback out of a results table.

        A training filter or an evaluation query drops estimated rows, so this flag
        is what stops a modelled value from ever being reported as observed
        (CONVENTIONS §10.4).
        """
        p = profile(*[(7, WEEKDAY, hour, 100.0 + hour) for hour in range(24)])

        series = p.fill_range(utc(2026, 7, 6), utc(2026, 7, 6, 3))

        assert series
        assert all(observation.is_estimated for observation in series)
        assert all("seasonal_profile" in observation.source for observation in series)

    def test_slots_are_half_hourly_and_share_the_hourly_mean(self):
        # Storage is half-hourly (ARCHITECTURE §4) but the profile is hourly, so
        # both halves of an hour get the same value — a documented loss of detail.
        p = profile((7, WEEKDAY, 0, 150.0), (7, WEEKDAY, 1, 160.0))

        series = p.fill_range(utc(2026, 7, 6), utc(2026, 7, 6, 2))

        assert [o.ts for o in series] == [
            utc(2026, 7, 6),
            utc(2026, 7, 6, 0, 30),
            utc(2026, 7, 6, 1),
            utc(2026, 7, 6, 1, 30),
        ]
        assert [o.intensity_gco2_kwh for o in series] == [150.0, 150.0, 160.0, 160.0]

    def test_slots_with_no_bucket_are_omitted_not_invented(self):
        """A partial fallback must be visibly partial.

        Returning a full-length series with invented values for the gaps would be
        indistinguishable from a complete one, and the caller would have no way to
        know it was scheduling against fiction.
        """
        p = profile((7, WEEKDAY, 0, 150.0))  # hour 1 missing

        series = p.fill_range(utc(2026, 7, 6), utc(2026, 7, 6, 2))

        assert len(series) == 2  # only hour 0's two slots
        assert [o.ts for o in series] == [utc(2026, 7, 6), utc(2026, 7, 6, 0, 30)]

    def test_the_range_is_half_open(self):
        p = profile(*[(7, WEEKDAY, hour, 100.0) for hour in range(24)])

        series = p.fill_range(utc(2026, 7, 6), utc(2026, 7, 6, 1))

        assert len(series) == 2
        assert series[-1].ts == utc(2026, 7, 6, 0, 30)

    def test_a_month_boundary_switches_buckets(self):
        # 30 June is a Tuesday in 2026; 1 July is a Wednesday. Same day type,
        # different month.
        p = profile((6, WEEKDAY, 23, 300.0), (7, WEEKDAY, 0, 100.0))

        series = p.fill_range(utc(2026, 6, 30, 23), utc(2026, 7, 1, 1))

        assert [o.intensity_gco2_kwh for o in series] == [300.0, 300.0, 100.0, 100.0]

    def test_an_empty_range_fills_nothing(self):
        p = profile((7, WEEKDAY, 0, 150.0))

        assert p.fill_range(utc(2026, 7, 6), utc(2026, 7, 6)) == []

    def test_naive_datetimes_are_rejected(self):
        p = profile((7, WEEKDAY, 0, 150.0))

        with pytest.raises(ValueError, match="timezone-naive"):
            p.fill_range(datetime(2026, 7, 6), datetime(2026, 7, 7))  # noqa: DTZ001

    def test_a_custom_slot_width_is_honoured(self):
        # The solver works in hourly slots (settings.scheduler.slot_minutes), so the
        # provider has to be able to fill at that granularity too.
        p = profile(*[(7, WEEKDAY, hour, 100.0) for hour in range(24)])

        series = p.fill_range(utc(2026, 7, 6), utc(2026, 7, 6, 3), slot_minutes=60)

        assert len(series) == 3
        assert series[1].ts - series[0].ts == timedelta(hours=1)
