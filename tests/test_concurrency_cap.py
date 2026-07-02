"""Tests for max_concurrent_per_slot (per-slot capacity for a shared host
pool) and compute_peak_concurrency.

Context: sessions run on a pool of N licensed Zoom hosts. The scheduler must
treat "at most N groups may hold overlapping meeting times" as an explicit
input instead of relying on the historical implicit non-overlap. N=1
reproduces strict non-overlap; None reproduces historical behavior exactly.
"""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cohort_scheduler import (  # noqa: E402
    Person,
    compute_peak_concurrency,
    schedule,
)
from cohort_scheduler.scheduler import MINUTES_PER_WEEK  # noqa: E402

MON_9 = 9 * 60
TUE_9 = 24 * 60 + 9 * 60


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def clustered_people(n=12):
    """n people ALL available only Mon 09:00-10:00 and Tue 09:00-10:00.

    With 60-min meetings there are exactly two candidate slots, so 3 groups
    would historically all stack onto Mon 09:00 (first equal-quality option).
    """
    return [
        Person(
            id=f"p{i}",
            name=f"P{i}",
            intervals=[(MON_9, MON_9 + 60), (TUE_9, TUE_9 + 60)],
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# compute_peak_concurrency
# ---------------------------------------------------------------------------

def test_peak_empty():
    assert compute_peak_concurrency([]) == 0


def test_peak_disjoint():
    assert compute_peak_concurrency([(0, 60), (60, 120), (500, 560)]) == 1


def test_peak_boundary_touch_is_not_overlap():
    # [540, 600) and [600, 660) share only the boundary minute -> peak 1.
    assert compute_peak_concurrency([(540, 600), (600, 660)]) == 1


def test_peak_stacked():
    intervals = [(540, 600), (540, 600), (570, 630), (2000, 2060)]
    assert compute_peak_concurrency(intervals) == 3


def test_peak_wraparound():
    # Sunday 23:30 -> Monday 00:30 (wraps) vs Monday 00:00-01:00.
    sun_2330 = 6 * 24 * 60 + 23 * 60 + 30
    assert compute_peak_concurrency(
        [(sun_2330, sun_2330 + 60), (0, 60)]
    ) == 2


def test_peak_normalizes_out_of_range_start():
    # Same interval expressed shifted a whole week forward.
    assert compute_peak_concurrency(
        [(540, 600), (540 + MINUTES_PER_WEEK, 600 + MINUTES_PER_WEEK)]
    ) == 2


# ---------------------------------------------------------------------------
# max_concurrent_per_slot
# ---------------------------------------------------------------------------

def test_cap_validation():
    with pytest.raises(ValueError):
        schedule(clustered_people(4), max_concurrent_per_slot=0)


def test_no_cap_stacks_clustered_groups():
    """Baseline: without a cap, clustered availability stacks groups onto the
    same slot — the exact behavior that starves a 1-host Zoom pool."""
    random.seed(1)
    result = schedule(
        clustered_people(12),
        meeting_length=60,
        min_people=4,
        max_people=4,
        num_iterations=20,
        randomness=1.0,
    )
    assert len(result.groups) == 3
    assert result.peak_concurrency == 3  # all three pick Mon 09:00
    assert result.slot_capped_groups == []


def test_cap_2_limits_stacking_and_places_everyone():
    """cap=2 with 3 groups over 2 candidate slots: 2 stack on one slot, the
    third takes the other. Nobody is left without a time (soft capacity, not
    hard non-overlap)."""
    random.seed(1)
    result = schedule(
        clustered_people(12),
        meeting_length=60,
        min_people=4,
        max_people=4,
        num_iterations=20,
        randomness=1.0,
        max_concurrent_per_slot=2,
    )
    assert len(result.groups) == 3
    times = [g.selected_time for g in result.groups]
    assert all(t is not None for t in times)
    assert result.slot_capped_groups == []
    assert result.peak_concurrency == 2
    # No point in the week has >2 concurrent groups.
    for i, a in enumerate(times):
        overlapping = sum(1 for b in times if _overlaps(a, b))
        assert overlapping <= 2


def test_cap_1_is_strict_non_overlap():
    """N=1 == the old implicit non-overlap. With 3 groups and only 2 slots,
    one group cannot receive a time and is reported, never double-booked."""
    random.seed(1)
    result = schedule(
        clustered_people(12),
        meeting_length=60,
        min_people=4,
        max_people=4,
        num_iterations=20,
        randomness=1.0,
        max_concurrent_per_slot=1,
    )
    assert len(result.groups) == 3
    timed = [g for g in result.groups if g.selected_time is not None]
    assert len(timed) == 2
    assert len(result.slot_capped_groups) == 1
    assert result.slot_capped_groups[0].selected_time is None
    assert result.peak_concurrency == 1
    assert not _overlaps(timed[0].selected_time, timed[1].selected_time)


def test_cap_allows_sharing_when_it_is_the_only_option():
    """Two groups whose ONLY common slot is Mon 09:00 both get it at N=2:
    sharing is allowed, not just tolerated."""
    people = [
        Person(id=f"p{i}", name=f"P{i}", intervals=[(MON_9, MON_9 + 60)])
        for i in range(8)
    ]
    random.seed(1)
    result = schedule(
        people,
        meeting_length=60,
        min_people=4,
        max_people=4,
        num_iterations=20,
        randomness=1.0,
        max_concurrent_per_slot=2,
    )
    assert len(result.groups) == 2
    assert all(g.selected_time == (MON_9, MON_9 + 60) for g in result.groups)
    assert result.peak_concurrency == 2
    assert result.slot_capped_groups == []


def test_cap_prefers_spreading_before_stacking():
    """With 2 groups, 2 equal-quality slots and N=2, the assigner spreads
    (one group per slot) instead of stacking both on Mon 09:00."""
    random.seed(1)
    result = schedule(
        clustered_people(8),
        meeting_length=60,
        min_people=4,
        max_people=4,
        num_iterations=20,
        randomness=1.0,
        max_concurrent_per_slot=2,
    )
    assert len(result.groups) == 2
    times = sorted(g.selected_time for g in result.groups)
    assert times == [(MON_9, MON_9 + 60), (TUE_9, TUE_9 + 60)]
    assert result.peak_concurrency == 1


def test_cap_respects_balance_pass():
    """balance=True (default) runs between iteration search and final slot
    assignment; the hard cap is applied after balancing, so balanced
    solutions can never exceed the cap either."""
    random.seed(7)
    result = schedule(
        clustered_people(11),  # uneven -> balance_groups has work to do
        meeting_length=60,
        min_people=3,
        max_people=5,
        num_iterations=20,
        randomness=1.0,
        balance=True,
        max_concurrent_per_slot=2,
    )
    times = [g.selected_time for g in result.groups if g.selected_time]
    assert compute_peak_concurrency(times) <= 2


# ---------------------------------------------------------------------------
# Backward compatibility: max_concurrent_per_slot=None is byte-identical
# to the historical algorithm (golden snapshot generated by running the
# pre-change scheduler.py at the same seed).
# ---------------------------------------------------------------------------

def _golden_fixture_people():
    people = []
    for i in range(12):
        intervals = []
        if i % 3 == 0:
            intervals.append((9 * 60, 11 * 60))  # Mon 09-11
        if i % 3 in (0, 1):
            intervals.append((24 * 60 + 9 * 60, 24 * 60 + 11 * 60))  # Tue 09-11
        intervals.append((48 * 60 + 18 * 60, 48 * 60 + 20 * 60))  # Wed 18-20
        people.append(Person(id=f"p{i}", name=f"P{i}", intervals=intervals))
    return people


GOLDEN_SNAPSHOT = [
    (("p0", "p3", "p6", "p9"), (540, 600)),
    (("p1", "p10", "p4", "p7"), (1980, 2040)),
    (("p11", "p2", "p5", "p8"), (3960, 4020)),
]


def test_none_cap_matches_pre_change_golden_output():
    random.seed(42)
    result = schedule(
        _golden_fixture_people(),
        meeting_length=60,
        min_people=3,
        max_people=4,
        num_iterations=50,
        randomness=1.0,
        balance=True,
    )
    snapshot = sorted(
        (tuple(sorted(p.id for p in g.people)), g.selected_time)
        for g in result.groups
    )
    assert snapshot == GOLDEN_SNAPSHOT
    assert result.score == 12
    assert result.quality_score == pytest.approx(12.0)
    assert result.if_needed_count == 0
    # New observability fields have safe defaults on the legacy path.
    assert result.peak_concurrency == 1
    assert result.slot_capped_groups == []
