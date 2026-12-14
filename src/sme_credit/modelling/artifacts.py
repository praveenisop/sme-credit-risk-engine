"""Versioned model artifacts: joblib payload plus a metadata JSON with its SHA-256.

Loading refuses an artifact whose bytes do not match the recorded hash, or one that
was written by different scikit-learn or LightGBM versions (pickled models are not
guaranteed to behave the same across versions).
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy
import pandas
import sklearn

PINNED = {"sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        **PINNED,
    }


def save(payload: dict[str, Any], path: Path, metadata: dict[str, Any]) -> dict:
    path = Path(path)
    # A class defined in a script run as `python -m pkg.mod` pickles as
    # `__main__.Class` and cannot be loaded by any other process (e.g. the app).
    stranded = sorted(k for k, v in payload.items() if type(v).__module__ == "__main__")
    if stranded:
        raise ValueError(
            f"payload entries {stranded} have classes defined in __main__; "
            "import them from their package module before saving"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(payload, tmp, compress=3)
    tmp.replace(path)
    meta = {
        **metadata,
        "artifact": path.name,
        "artifact_sha256": sha256_file(path),
        "versions": versions(),
    }
    path.with_suffix(".json").write_text(
        json.dumps(meta, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    return meta


def load(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if sha256_file(path) != meta["artifact_sha256"]:
        raise RuntimeError(f"{path.name}: SHA-256 mismatch; refusing to load")
    for lib, ver in PINNED.items():
        if meta["versions"].get(lib) != ver:
            raise RuntimeError(
                f"{path.name}: written with {lib} {meta['versions'].get(lib)}, "
                f"this environment has {ver}"
            )
    return joblib.load(path), meta
