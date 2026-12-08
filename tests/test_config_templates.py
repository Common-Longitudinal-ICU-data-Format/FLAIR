"""Config templates shipped as package data, the flair_config contract, and the
config-driven snapshot rule (use_snapshot / snapshot_path).

`flair init-config` scaffolds from flair_benchmark/templates/; the scaffolded
flair_config.yaml must parse once its placeholders are valid; every key is
required; a JSON config is refused; a snapshot is never deleted.
All synthetic — no CLIF data is read.
"""

from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
import yaml
from typer.testing import CliRunner

from flair_benchmark import __version__
from flair_benchmark.cli import app
from flair_benchmark.cohort.clif import CONFIG_KEYS, read_flair_config
from flair_benchmark.cohort.stitch import (
    SnapshotError,
    open_snapshot,
    snapshot_dir,
    use_snapshot,
)
from flair_benchmark.constants import TEMPLATE_FILES

runner = CliRunner()


def _cfg(tmp_path, **over) -> Path:
    doc = {"site": "s", "data_directory": "/x", "filetype": "parquet",
           "timezone": "US/Eastern", "output_directory": str(tmp_path / "out"),
           "use_snapshot": False, "snapshot_path": str(tmp_path / "snap")}
    doc.update(over)
    doc = {k: v for k, v in doc.items() if v is not None}
    path = tmp_path / "flair_config.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


@pytest.fixture(autouse=True)
def _reset_snapshot():
    yield
    use_snapshot(None)


def test_templates_are_package_data():
    templates = files("flair_benchmark") / "templates"
    for name in TEMPLATE_FILES:
        assert (templates / name).is_file(), name
    cfg = yaml.safe_load((templates / "flair_config.yaml").read_text())
    assert set(cfg) == set(CONFIG_KEYS)
    assert cfg["use_snapshot"] is False
    feat = yaml.safe_load((templates / "feature_config.yaml").read_text())
    assert feat["flair_config"] == "flair_config.yaml"


def test_init_config_writes_templates(tmp_path):
    res = runner.invoke(app, ["init-config", "--out", str(tmp_path)])
    assert res.exit_code == 0, res.output
    templates = files("flair_benchmark") / "templates"
    for name in TEMPLATE_FILES:
        assert (tmp_path / name).read_text() == (templates / name).read_text()


def test_init_config_skips_existing_unless_force(tmp_path):
    target = tmp_path / "flair_config.yaml"
    target.write_text("{}")
    res = runner.invoke(app, ["init-config", "--out", str(tmp_path)])
    assert res.exit_code == 0 and "skip" in res.output
    assert target.read_text() == "{}"

    res = runner.invoke(app, ["init-config", "--out", str(tmp_path), "--force"])
    assert res.exit_code == 0
    assert target.read_text() != "{}"


def test_scaffolded_flair_config_parses(tmp_path):
    runner.invoke(app, ["init-config", "--out", str(tmp_path)])
    cfg = read_flair_config(str(tmp_path / "flair_config.yaml"))
    assert set(cfg) == set(CONFIG_KEYS)
    assert cfg["use_snapshot"] is False


@pytest.mark.parametrize("key", CONFIG_KEYS)
def test_every_key_is_required(tmp_path, key):
    with pytest.raises(ValueError, match=key):
        read_flair_config(str(_cfg(tmp_path, **{key: None})))


def test_json_config_is_refused(tmp_path):
    path = tmp_path / "clif_config.json"
    path.write_text('{"site": "s"}')
    with pytest.raises(ValueError, match="init-config"):
        read_flair_config(str(path))


def test_use_snapshot_must_be_yes_or_no(tmp_path):
    with pytest.raises(ValueError, match="use_snapshot"):
        read_flair_config(str(_cfg(tmp_path, use_snapshot="maybe")))


def test_read_flair_config_rejects_stitch_interval(tmp_path):
    # The stitch gap is fixed in constants.py; a config still setting it must fail,
    # not be silently ignored.
    with pytest.raises(ValueError, match="stitch_time_interval_hours"):
        read_flair_config(str(_cfg(tmp_path, stitch_time_interval_hours=12)))


def test_read_flair_config_rejects_cache_directory(tmp_path):
    with pytest.raises(ValueError, match="cache_directory"):
        read_flair_config(str(_cfg(tmp_path, cache_directory="./output")))


def test_snapshot_dir_never_inside_data_directory(tmp_path):
    cfg = {"site": "My Site", "data_directory": "/data/clif"}
    assert snapshot_dir(cfg) == Path("output") / f"my_site_flair_v{__version__}"
    assert snapshot_dir({**cfg, "snapshot_path": str(tmp_path / "s")}) == tmp_path / "s"
    use_snapshot(tmp_path / "snap")
    assert snapshot_dir(cfg) == tmp_path / "snap"


# --------------------------------------------------------------------------- #
# open_snapshot: the config-driven rule
# --------------------------------------------------------------------------- #
def _write_index(snap: Path) -> None:
    snap.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"hospitalization_id": ["h1"], "hospitalization_join_id": ["h1"],
                  "patient_id": ["p1"]}).write_parquet(snap / "encounter_index.parquet")


def test_use_snapshot_no_stops_when_a_snapshot_exists(tmp_path):
    cfg = read_flair_config(str(_cfg(tmp_path)))
    _write_index(tmp_path / "snap")
    with pytest.raises(SnapshotError, match="use_snapshot: yes"):
        open_snapshot(cfg)
    assert (tmp_path / "snap" / "encounter_index.parquet").exists()   # never deleted


def test_use_snapshot_no_creates_on_an_empty_path(tmp_path):
    cfg = read_flair_config(str(_cfg(tmp_path)))
    assert open_snapshot(cfg) == tmp_path / "snap"
    assert snapshot_dir(cfg) == tmp_path / "snap"


def test_use_snapshot_yes_requires_the_index(tmp_path):
    cfg = read_flair_config(str(_cfg(tmp_path, use_snapshot=True)))
    with pytest.raises(SnapshotError, match="no encounter_index"):
        open_snapshot(cfg)
    _write_index(tmp_path / "snap")
    assert open_snapshot(cfg) == tmp_path / "snap"


def test_load_task_without_config_snapshot_flags(tmp_path):
    res = runner.invoke(app, ["load-task", "icu_readmission", "--flair-config",
                              str(_cfg(tmp_path)), "--snapshot", "x"])
    assert res.exit_code != 0                       # --snapshot no longer exists


def test_load_task_stops_instead_of_replacing_a_snapshot(tmp_path):
    _write_index(tmp_path / "snap")
    res = runner.invoke(app, ["load-task", "icu_readmission",
                              "--flair-config", str(_cfg(tmp_path))])
    assert res.exit_code == 1
    assert "Snapshot exists" in res.output
    assert (tmp_path / "snap" / "encounter_index.parquet").exists()


def test_multi_task_load_records_every_task_on_one_snapshot(tmp_path, monkeypatch):
    """One load-task call builds the snapshot once and keeps every task's hashes."""
    import flair_benchmark.cli as cli
    from flair_benchmark.cohort import snapshot as snap_hashes

    built = []

    def fake_load_one(task, module, flair_config, cfg, snap):
        built.append(task)
        _write_index(snap)                          # the first build writes the index
        snap_hashes.write_task_hashes(
            snap, site="s", flair_version=__version__, index_sha256="i",
            task=task, metadata={"task_script_sha256": task, "cohort_sha256": "c",
                                 "train_cohort_sha256": "tr", "test_cohort_sha256": "te"})

    monkeypatch.setattr(cli, "_load_one_task", fake_load_one)
    monkeypatch.setattr("flair_benchmark.tasks.get_task",
                        lambda name: SimpleNamespace(META={"name": name}))
    res = runner.invoke(app, ["load-task", "icu_readmission", "icu_daily_mortality",
                              "--flair-config", str(_cfg(tmp_path))])
    assert res.exit_code == 0, res.output
    assert built == ["icu_readmission", "icu_daily_mortality"]
    tasks = snap_hashes.read_hashes(tmp_path / "snap")["tasks"]
    assert set(tasks) == {"icu_readmission", "icu_daily_mortality"}


def test_the_sample_feature_config_at_the_repo_root_loads(tmp_path):
    """The sample at the repo root must stay usable with `flair fe-meds`."""
    from flair_benchmark.features._config import load_feature_config

    sample = Path(__file__).resolve().parents[1] / "feature_config.yaml"
    (tmp_path / "feature_config.yaml").write_text(sample.read_text())
    _cfg(tmp_path)   # the flair_config.yaml the sample points to, next to it

    feature_cfg, flair_cfg = load_feature_config(str(tmp_path / "feature_config.yaml"))

    assert flair_cfg["site"] == "s"
    assert "meds_stream" in feature_cfg
