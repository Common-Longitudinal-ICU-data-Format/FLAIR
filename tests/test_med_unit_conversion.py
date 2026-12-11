"""clifpy's medication dose conversion runs with the pinned dependencies.

clifpy 3.0.1's converter calls DuckDBPyRelation.fetchone(), which duckdb 2.0
removed; on duckdb 2.x every MED_CON / MED_INT conversion raised. This runs the
real converter on two synthetic rows with FLAIR's own preferred units.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl
import yaml

import flair_benchmark.meds_etl as etl

CONCEPTS = Path(etl.__file__).parent / "concepts"


def _preferred(yml: str) -> dict:
    cfg = yaml.safe_load((CONCEPTS / yml).read_text())
    table = next(k for k in cfg if k not in {"elf_version", "subject_id_col"})
    return cfg[table]["medication"]["unit_conversion"]["preferred_units"]


def test_weight_based_infusion_is_converted_with_flair_preferred_units():
    from clifpy.utils.unit_converter import convert_dose_units_by_med_category

    t = datetime(2020, 1, 1, 12)
    med = pl.DataFrame({
        "hospitalization_id": ["h1"],
        "admin_dttm": [t],
        "med_category": ["norepinephrine"],
        "med_dose": [8.0],
        "med_dose_unit": ["mcg/min"],
    })
    vitals = pl.DataFrame({
        "hospitalization_id": ["h1"],
        "recorded_dttm": [datetime(2020, 1, 1, 8)],
        "vital_category": ["weight_kg"],
        "vital_value": [80.0],
    })
    out, _ = convert_dose_units_by_med_category(
        med_df=med, vitals_df=vitals, preferred_units=_preferred("MED_CON.yaml"),
        override=True, return_format="polars")
    row = out.row(0, named=True)
    assert row["_convert_status"] == "success"
    assert row["med_dose_unit_converted"] == "mcg/kg/min"
    assert abs(row["med_dose_converted"] - 0.1) < 1e-9


def test_intermittent_preferred_units_are_recognised():
    """'units' and 'grams' were rejected by clifpy 2.1.0; 3.0.1 accepts them."""
    from clifpy.utils.unit_converter import convert_dose_units_by_med_category

    t = datetime(2020, 1, 1, 12)
    med = pl.DataFrame({
        "hospitalization_id": ["h1", "h1"],
        "admin_dttm": [t, t],
        "med_category": ["insulin", "magnesium"],
        "med_dose": [4.0, 2.0],
        "med_dose_unit": ["units", "grams"],
    })
    out, _ = convert_dose_units_by_med_category(
        med_df=med, preferred_units=_preferred("MED_INT.yaml"),
        override=True, return_format="polars")
    got = {r["med_category"]: (r["med_dose_converted"], r["med_dose_unit_converted"],
                               r["_convert_status"]) for r in out.iter_rows(named=True)}
    assert got == {"insulin": (4.0, "units", "success"),
                   "magnesium": (2.0, "grams", "success")}
