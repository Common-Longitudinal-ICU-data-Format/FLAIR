"""Which respiratory rows mean "the tube is out", and which mean "tracheostomy".

Decisions (docs/adr/0001-cohort-definitions.md, section 9):
  * Ventilation ends only on a named off-ventilator device: NIPPV, CPAP,
    High Flow NC, Face Mask, Nasal Cannula, Room Air.
  * "Other" means the device is unknown. It is skipped: a T-piece breathing
    trial (filed under Other by CLIF-MIMIC) is not an extubation, and going back
    on the ventilator after it is not a reintubation.
  * A tracheostomy is the CLIF `tracheostomy` flag = 1, and nothing else. A
    Trach Collar row without the flag is skipped.
  * An off-ventilator row followed by ventilation within 30 minutes is not an
    extubation. The run reports how often each of these happened.
"""

from __future__ import annotations

import warnings
from datetime import datetime, timedelta

import polars as pl
import pytest

from flair_benchmark.cohort import strobe
from flair_benchmark.cohort.events import (
    TUBE_IS_OUT,
    detect_imv_episodes,
    report_trach_flag_unused,
)

T0 = datetime(2020, 1, 1, 0, 0)


def _h(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def _resp(rows) -> pl.DataFrame:
    """rows: (hours from T0, device_category, tracheostomy flag)."""
    return pl.DataFrame({
        "hospitalization_id": ["h"] * len(rows),
        "recorded_dttm": [_h(r[0]) for r in rows],
        "device_category": [r[1] for r in rows],
        "tracheostomy": [r[2] for r in rows],
    })


def test_the_devices_that_mean_the_tube_is_out_are_clif_values():
    assert TUBE_IS_OUT == {"nippv", "cpap", "high flow nc", "face mask",
                           "nasal cannula", "room air"}


@pytest.mark.parametrize("device", ["NIPPV", "CPAP", "High Flow NC", "Face Mask",
                                    "Nasal Cannula", "Room Air"])
def test_a_named_off_ventilator_device_ends_ventilation(device):
    out = detect_imv_episodes(_resp([(0, "IMV", 0), (6, "IMV", 0), (10, device, 0)]))
    assert out["episode_end_dttm"].to_list() == [_h(10)]


def test_an_unknown_device_does_not_end_ventilation():
    """A T-piece trial at 08:00-09:00 (filed as Other), back on the ventilator,
    extubated to nasal cannula at 14:00: one ventilation, ended at 14:00."""
    out = detect_imv_episodes(_resp([
        (0, "IMV", 0), (6, "IMV", 0),
        (8, "Other", 0), (9, "Other", 0),
        (10, "IMV", 0), (12, "IMV", 0),
        (14, "Nasal Cannula", 0), (15, "Nasal Cannula", 0),
    ]))
    assert out["episode_start_dttm"].to_list() == [_h(0)]
    assert out["episode_end_dttm"].to_list() == [_h(14)]
    assert out["skipped_unknown_device"].to_list() == [True]
    assert out["skipped_trach_collar"].to_list() == [False]


def test_a_trach_collar_row_without_the_flag_is_skipped_not_a_tracheostomy():
    out = detect_imv_episodes(_resp([
        (0, "IMV", 0), (6, "IMV", 0),
        (8, "Trach Collar", 0),
        (10, "IMV", 0),
        (14, "Nasal Cannula", 0),
    ]))
    assert out["episode_end_dttm"].to_list() == [_h(14)]
    assert out["is_pre_existing_trach"].to_list() == [False]
    assert out["skipped_trach_collar"].to_list() == [True]


@pytest.mark.parametrize("device", ["Trach Collar", "IMV", "Nasal Cannula"])
def test_the_tracheostomy_flag_alone_marks_a_tracheostomy(device):
    out = detect_imv_episodes(_resp([(0, "IMV", 0), (6, "IMV", 0), (8, device, 1),
                                     (20, "IMV", 0), (30, "Nasal Cannula", 0)]))
    assert out["episode_end_dttm"].to_list() == [_h(8)]     # closed at the flag
    assert out.height == 1                                  # nothing counted after it


def test_a_table_without_the_tracheostomy_column_stops_the_build():
    resp = _resp([(0, "IMV", 0), (10, "Nasal Cannula", 0)]).drop("tracheostomy")
    with pytest.raises(ValueError, match="tracheostomy"):
        detect_imv_episodes(resp)


def test_ventilation_resumed_within_30_minutes_cancels_the_extubation():
    out = detect_imv_episodes(_resp([
        (0, "IMV", 0), (6, "IMV", 0),
        (9, "Nasal Cannula", 0), (9.25, "IMV", 0),         # back on in 15 min
        (14, "Nasal Cannula", 0),
    ]))
    assert out["episode_end_dttm"].to_list() == [_h(14)]
    assert out["extubation_cancelled"].to_list() == [True]


def test_ventilation_resumed_after_30_minutes_is_a_second_episode():
    out = detect_imv_episodes(_resp([
        (0, "IMV", 0), (6, "IMV", 0),
        (9, "Nasal Cannula", 0), (10, "IMV", 0), (11, "IMV", 0),
        (14, "Nasal Cannula", 0),
    ]))
    assert out["episode_end_dttm"].to_list() == [_h(9), _h(14)]
    assert out["extubation_cancelled"].to_list() == [False, False]


def test_only_the_first_ventilation_is_audited():
    """The task uses the first ventilation; skipped rows in a later one are not
    counted against it."""
    out = detect_imv_episodes(_resp([
        (0, "IMV", 0), (6, "IMV", 0), (9, "Nasal Cannula", 0),
        (20, "IMV", 0), (22, "Other", 0), (24, "IMV", 0), (30, "Nasal Cannula", 0),
    ]))
    assert out["skipped_unknown_device"].to_list() == [False, False]


def test_trach_collar_without_any_tracheostomy_flag_is_reported():
    """The rule depends on the flag being filled in. Trach Collar rows with the
    flag never set mean tracheostomy patients cannot be identified."""
    strobe.reset()
    with pytest.warns(UserWarning, match="tracheostomy flag"):
        report_trach_flag_unused(_resp([(0, "IMV", 0), (8, "Trach Collar", 0)]))
    assert any("tracheostomy flag" in n for n in strobe.flow()["notes"])


@pytest.mark.parametrize("rows", [
    [(0, "IMV", 0), (8, "Trach Collar", 1)],          # the flag is used
    [(0, "IMV", 0), (8, "Nasal Cannula", 0)],         # no trach collar at all
])
def test_no_report_when_the_flag_is_used_or_not_needed(rows):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report_trach_flag_unused(_resp(rows))
