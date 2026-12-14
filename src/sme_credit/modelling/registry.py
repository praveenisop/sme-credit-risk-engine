"""The authoritative experiment registry: ``reports/experiments/registry.json``.

One record per experiment, keyed by ``id``. Re-running an experiment replaces its
record. A Markdown rendering is written beside the JSON for reading on GitHub.

Test-window protocol (recorded in every record): the FY2012-2014 primary test window
was inspected during the Phase 2 diagnosis. It is labelled ``test_exploratory`` and is
never used for selection, tuning or calibration.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TEST_PROTOCOL = (
    "FY2012-2014 outcomes were inspected during the Phase 2 diagnosis; "
    "reported as exploratory, never used for any decision."
)
STATUSES = {"superseded", "champion", "challenger", "sensitivity", "rejected"}
REQUIRED = {"id", "family", "status", "training_window", "features", "validation"}


def load(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def upsert(path: Path, record: dict[str, Any]) -> list[dict[str, Any]]:
    missing = REQUIRED - set(record)
    if missing:
        raise ValueError(f"registry record missing fields: {sorted(missing)}")
    if record["status"] not in STATUSES:
        raise ValueError(f"unknown status: {record['status']}")
    record = {**record, "test_protocol": TEST_PROTOCOL}
    records = [r for r in load(path) if r["id"] != record["id"]]
    records.append(record)
    records.sort(key=lambda r: r["id"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(records, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    write_markdown(path.with_suffix(".md"), records)
    return records


def _fmt(x: Any, digits: int = 4) -> str:
    return "" if x is None else f"{x:.{digits}f}"


def write_markdown(path: Path, records: list[dict[str, Any]]) -> None:
    lines = [
        "# Experiment registry",
        "",
        "Generated from `registry.json`. Validation decides. Test is **exploratory**:",
        TEST_PROTOCOL,
        "",
        "| id | family | status | training window | calibration | val log loss "
        "| val ROC-AUC | val Brier | test ROC-AUC (expl.) | test mean pred. (expl.) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        v = r["validation"]
        t = r.get("test_exploratory") or {}
        win = r["training_window"]
        lines.append(
            f"| {r['id']} | {r['family']} | {r['status']} | FY{win[0]}-{win[1]} "
            f"| {r.get('calibration', 'none')} | {_fmt(v.get('log_loss'), 5)} "
            f"| {_fmt(v.get('roc_auc'))} | {_fmt(v.get('brier'), 5)} "
            f"| {_fmt(t.get('roc_auc'))} | {_fmt(t.get('mean_predicted'))} |"
        )
    lines.append("")
    for r in records:
        if r.get("notes"):
            lines.append(f"- **{r['id']}**: {r['notes']}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
