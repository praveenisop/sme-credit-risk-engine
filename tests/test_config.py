"""Tests for the configuration loader."""

from pathlib import Path

import pytest

from sme_credit.config import DEFAULT_CONFIG_PATH, load_config


def test_default_config_loads_seed_and_paths():
    cfg = load_config()
    assert cfg.random_seed == 42
    assert cfg.paths.root == DEFAULT_CONFIG_PATH.parent.parent
    assert cfg.paths.raw_data == cfg.paths.root / "data" / "raw"
    assert cfg.paths.interim_data == cfg.paths.root / "data" / "interim"
    assert cfg.paths.processed_data == cfg.paths.root / "data" / "processed"


def test_paths_are_resolved_relative_to_config_root(tmp_path: Path):
    (tmp_path / "configs").mkdir()
    cfg_file = tmp_path / "configs" / "test.toml"
    cfg_file.write_text(
        """
[project]
random_seed = 7

[paths]
raw_data = "d/raw"
interim_data = "d/int"
processed_data = "d/proc"
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.random_seed == 7
    assert cfg.paths.root == tmp_path
    assert cfg.paths.raw_data == tmp_path / "d" / "raw"


def test_seed_must_be_an_integer(tmp_path: Path):
    (tmp_path / "configs").mkdir()
    cfg_file = tmp_path / "configs" / "bad.toml"
    cfg_file.write_text(
        '[project]\nrandom_seed = "42"\n\n'
        '[paths]\nraw_data = "a"\ninterim_data = "b"\nprocessed_data = "c"\n',
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match="random_seed must be an integer"):
        load_config(cfg_file)


def test_missing_key_fails_early(tmp_path: Path):
    (tmp_path / "configs").mkdir()
    cfg_file = tmp_path / "configs" / "incomplete.toml"
    cfg_file.write_text("[project]\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_config(cfg_file)
