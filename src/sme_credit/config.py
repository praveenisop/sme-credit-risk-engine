"""Load the project configuration from configs/base.toml.

Design notes:
- The standard-library ``tomllib`` reads the file, so no extra dependency is needed.
- Values are returned in frozen dataclasses so that no code can change the seed
  or paths halfway through a run.
- Paths in the file are relative to the project root. The root is the parent of
  the folder that holds the config file, so the loader does not depend on the
  current working directory.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

# src/sme_credit/config.py -> parents[0] is sme_credit, [1] is src, [2] is the root.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "base.toml"


@dataclass(frozen=True)
class Paths:
    root: Path
    raw_data: Path
    interim_data: Path
    processed_data: Path


@dataclass(frozen=True)
class Config:
    random_seed: int
    paths: Paths


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Config:
    """Read a TOML config file and return a validated ``Config``.

    Raises ``KeyError`` if a required key is missing and ``TypeError`` if the
    seed is not an integer. Failing early is better than failing in the middle
    of a long model run.
    """
    config_path = Path(config_path).resolve()
    with config_path.open("rb") as f:
        raw = tomllib.load(f)

    seed = raw["project"]["random_seed"]
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError(f"random_seed must be an integer, got {seed!r}")

    root = config_path.parent.parent
    paths = raw["paths"]
    return Config(
        random_seed=seed,
        paths=Paths(
            root=root,
            raw_data=root / paths["raw_data"],
            interim_data=root / paths["interim_data"],
            processed_data=root / paths["processed_data"],
        ),
    )
