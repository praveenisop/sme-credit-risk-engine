"""Small-cell disclosure control for published tables."""

import pandas as pd
import pytest

from sme_credit.app_bundle import check_privacy
from sme_credit.disclosure import (
    MIN_CELL,
    small_cell_violations,
    suppress_small_cells,
)


def _states():
    return pd.DataFrame(
        {
            "state": ["AA", "BB", "CC"],
            "u_mean": [0.1, -0.2, 0.0],
            "training_loans": [1, MIN_CELL - 1, MIN_CELL],
            "training_rate": [1.0, 0.2, 0.1],
        }
    )


def test_rates_for_small_groups_are_blanked_and_others_kept():
    out = suppress_small_cells(_states())
    assert out["training_rate"].isna().tolist() == [True, True, False]
    assert out["training_rate"].iloc[2] == 0.1
    # Counts and model parameters are not outcomes and stay published.
    assert out["training_loans"].tolist() == [1, MIN_CELL - 1, MIN_CELL]
    assert out["u_mean"].tolist() == [0.1, -0.2, 0.0]
    assert small_cell_violations(out) == []


def test_violation_is_reported_for_unsuppressed_table():
    assert small_cell_violations(_states())


def test_bundle_privacy_check_rejects_small_cells(tmp_path):
    path = tmp_path / "state_effects.csv"
    _states().to_csv(path, index=False)
    with pytest.raises(ValueError, match="small-cell"):
        check_privacy(path)
    suppress_small_cells(_states()).to_csv(path, index=False)
    check_privacy(path)


def test_tables_without_count_columns_are_untouched():
    df = pd.DataFrame({"window": ["validation"], "psi": [0.02]})
    pd.testing.assert_frame_equal(suppress_small_cells(df), df)


def test_phase5_count_columns_guard_outcomes():
    import pandas as pd

    from sme_credit.disclosure import small_cell_violations

    for count in ("loans", "n", "rows"):
        bad = pd.DataFrame({count: [10, 5000], "observed_rate": [1.0, 0.05]})
        assert small_cell_violations(bad), count
        ok = pd.DataFrame({count: [10, 5000], "observed_rate": [None, 0.05]})
        assert not small_cell_violations(ok), count
    # Model outputs (not outcomes) may be shown for small pooled groups.
    pooled = pd.DataFrame({"loans": [10], "mean_pd": [0.05], "el_lender": [1.0]})
    assert not small_cell_violations(pooled)
