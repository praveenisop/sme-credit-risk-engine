"""Monitoring alert logic on synthetic cohorts with known answers.

Key property (Phase 6): a structural data change in a configured feature must not
classify every cohort as model deterioration, but it must still be reported, and
genuine predictive drift must still raise an alert.
"""

import numpy as np
import pandas as pd

from sme_credit import monitoring as mon
from sme_credit.baseline.features import FeatureSchema
from sme_credit.validation import stats as vs

M = dict(
    psi_amber=0.10,
    psi_red=0.25,
    oe_amber=0.15,
    oe_red=0.30,
    auc_drop_amber=0.03,
    auc_drop_red=0.06,
    min_loans=500,
    structural_features=["prog"],
    unseen_share_amber=0.05,
    unseen_share_red=0.10,
    structural_mix_amber=0.10,
    structural_mix_red=0.20,
)
SCHEMA = FeatureSchema(
    numeric=("amt",), log_numeric=("amt",), categorical=("prog", "sector")
)


def test_states_and_worst():
    assert mon.state(0.05, 0.1, 0.25) == mon.GREEN
    assert mon.state(0.10, 0.1, 0.25) == mon.GREEN  # boundary: strictly greater alerts
    assert mon.state(0.2, 0.1, 0.25) == mon.AMBER
    assert mon.state(0.3, 0.1, 0.25) == mon.RED
    assert mon.state(np.nan, 0.1, 0.25) == mon.NOT_ASSESSED
    assert mon.oe_state(1.10, 0.15, 0.30) == mon.GREEN
    assert mon.oe_state(0.80, 0.15, 0.30) == mon.AMBER
    assert mon.oe_state(1.40, 0.15, 0.30) == mon.RED
    assert mon.worst([mon.GREEN, mon.NOT_ASSESSED, mon.AMBER]) == mon.AMBER
    assert mon.worst([mon.NOT_ASSESSED]) == mon.NOT_ASSESSED
    assert set(mon.ACTIONS) == {mon.GREEN, mon.AMBER, mon.RED, mon.NOT_ASSESSED}


def test_unseen_share_counts_only_new_categories():
    ref = pd.Series(["A", "B", "A", None])
    cur = pd.Series(["A", "C", "C", None])  # None is a level ("MISSING") seen in ref
    assert mon.unseen_share(ref, cur) == 0.5


def test_structural_state_uses_the_worse_of_mix_change_and_unseen_share():
    assert mon.structural_state(0.02, 0.0, M) == mon.GREEN
    assert mon.structural_state(0.02, 0.2, M) == mon.RED  # unseen share alone
    assert mon.structural_state(0.5, 0.0, M) == mon.RED  # mix change alone
    assert mon.structural_state(np.nan, np.nan, M) == mon.NOT_ASSESSED


def _cohorts(seed=0):
    """Training population, then three cohorts of 3,000 loans each.

    2001: same distributions as training (calibrated predictions).
    2002: structural change only: prog is a new code (unseen in training).
    2003: predictive change: sector is a new level and PDs are understated 2x.
    """
    rng = np.random.default_rng(seed)
    n = 4000
    train = pd.DataFrame(
        {
            "amt": rng.lognormal(11, 1, n),
            "prog": rng.choice(["A", "B"], n),
            "sector": rng.choice(["X", "Y"], n),
        }
    )
    p_train = rng.uniform(0.02, 0.2, n)
    frames, ps = [], []
    spec = [
        (2001, ["A", "B"], ["X", "Y"], 1.0),
        (2002, ["C"], ["X", "Y"], 1.0),
        (2003, ["A", "B"], ["Z"], 2.0),
    ]
    for fy, progs, sectors, mult in spec:
        size = 3000
        p = rng.uniform(0.02, 0.2, size)
        y = (rng.random(size) < np.clip(p * mult, 0, 1)).astype(float)
        frames.append(
            pd.DataFrame(
                {
                    "ApprovalFY": fy,
                    "window": "test",
                    "y": y,
                    "amt": rng.lognormal(11, 1, size),
                    "prog": rng.choice(progs, size),
                    "sector": rng.choice(sectors, size),
                }
            )
        )
        ps.append(p)
    df = pd.concat(frames, ignore_index=True)
    p_all = np.concatenate(ps)
    auc_ref = vs.full_metrics(
        df.loc[df["ApprovalFY"] == 2001, "y"].to_numpy(), p_all[:3000]
    )["roc_auc"]
    return train, p_train, df, p_all, auc_ref


def _run(m):
    train, p_train, df, p_all, auc_ref = _cohorts()
    out = mon.cohort_monitoring(df, p_all, p_all, p_train, train, SCHEMA, auc_ref, m)
    return out.set_index("ApprovalFY")


def test_structural_change_alone_does_not_make_every_cohort_red():
    out = _run(M)
    assert out.at[2002, "structural_state"] == mon.RED  # unseen programme code
    assert out.at[2002, "structural_unseen_share"] == 1.0
    assert out.at[2002, "overall_state"] != mon.RED  # not model deterioration
    assert out.at[2001, "overall_state"] == mon.GREEN


def test_structural_feature_mix_change_is_still_reported():
    out = _run(M)
    assert out.at[2002, "tvd_prog"] > M["structural_mix_red"]
    assert out.at[2002, "structural_mix_change"] == out.at[2002, "tvd_prog"]
    assert out.at[2002, "structural_feature"] == "prog"
    assert "structural_psi" not in out.columns  # retired: PSI floor artefact


def test_predictive_drift_still_triggers_alerts():
    out = _run(M)
    assert out.at[2003, "feature_psi_state"] == mon.RED  # new sector level
    assert out.at[2003, "max_psi_feature"] == "sector"
    assert out.at[2003, "oe_state"] == mon.RED  # PDs understated 2x
    assert out.at[2003, "overall_state"] == mon.RED
    assert out.at[2003, "structural_state"] == mon.GREEN  # prog unchanged there


def test_status_is_derived_from_the_exclusion_not_fixed():
    # Removing the structural exclusion must change the outcome of the structural
    # cohort: the GREEN/RED pattern comes from the evidence and the rule.
    out = _run({**M, "structural_features": []})
    assert out.at[2002, "overall_state"] == mon.RED
    assert out.at[2002, "max_psi_feature"] == "prog"


def test_small_cohort_is_not_assessed_and_actions_match_states():
    train, p_train, df, p_all, auc_ref = _cohorts()
    tiny = df.iloc[:100].assign(ApprovalFY=2004)
    both = pd.concat([df, tiny], ignore_index=True)
    p2 = np.concatenate([p_all, p_all[:100]])
    out = mon.cohort_monitoring(
        both, p2, p2, p_train, train, SCHEMA, auc_ref, M
    ).set_index("ApprovalFY")
    assert out.at[2004, "oe_state"] == mon.NOT_ASSESSED
    assert np.isnan(out.at[2004, "oe_ratio"])
    assert (out["action"] == out["overall_state"].map(mon.ACTIONS)).all()
    assert (
        out["structural_action"] == out["structural_state"].map(mon.STRUCTURAL_ACTION)
    ).all()


def test_segment_alerts_respect_suppression():
    seg = pd.DataFrame(
        {
            "window": "test",
            "segment": "s",
            "level": ["a", "b", "c"],
            "loans": [1000, 1000, 10],
            "suppressed": [False, False, True],
            "observed_rate": [0.1, 0.1, np.nan],
            "mean_pd": [0.1, 0.05, np.nan],
            "oe_ratio": [1.0, 2.0, np.nan],
        }
    )
    out = mon.segment_alerts(seg, M)
    assert out["oe_state"].tolist() == [mon.GREEN, mon.RED, mon.NOT_ASSESSED]


def test_thresholds_table_has_rationale_and_structural_rows():
    t = mon.thresholds_table(M)
    assert {
        "score_psi",
        "max_feature_psi",
        "structural_mix_change",
        "structural_unseen_share",
        "oe_ratio",
        "auc_drop",
    } <= set(t["indicator"])
    assert t["rationale"].str.len().min() > 20


def test_version_record_hashes_configs(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/a.toml").write_text("x = 1\n")
    (tmp_path / "models/phase9").mkdir(parents=True)
    (tmp_path / "models/phase9/m.json").write_text('{"artifact_sha256": "abc"}')
    v = mon.version_record(tmp_path)
    digest = v["config_sha256"]["configs/a.toml"]
    assert digest and len(digest) == 64
    assert v["model_artifacts_sha256"] == {"models/phase9/m.joblib": "abc"}
    assert "numpy" in v["package_versions"]
