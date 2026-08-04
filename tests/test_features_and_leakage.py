"""Focused tests for feature-compatibility checks and the cheap leakage probe."""

from __future__ import annotations

import numpy as np

from training_pipeline.adapters.tabular import (
    check_feature_compatibility,
    leakage_probe,
)
from conftest import make_contract, good_dataset


# --------------------------------------------------------------------------- #
# Feature compatibility
# --------------------------------------------------------------------------- #
def test_feature_check_unknown_feature_fails():
    contract = make_contract(features=["f1", "f2"])
    res = check_feature_compatibility(contract, ["f1", "f3_unknown"])
    assert not res.passed
    assert any(v["check"] == "feature.unknown" for v in res.violations)
    assert res.violations[0]["feature"] == "f3_unknown"


def test_feature_check_pii_field_as_feature_fails():
    contract = make_contract(features=["f1", "f2"], with_pii=True)
    res = check_feature_compatibility(contract, ["f1", "ssn_dummy"])
    assert not res.passed
    assert any(v["check"] == "feature.pii" for v in res.violations)


def test_feature_check_secret_field_as_feature_fails():
    contract = make_contract(features=["f1", "f2"], with_secret=True)
    res = check_feature_compatibility(contract, ["f1", "api_token"])
    assert not res.passed
    assert any(v["check"] == "feature.secret" for v in res.violations)


def test_feature_check_metadata_role_feature_fails():
    contract = make_contract(features=["f1", "f2"])
    # 'rationale' is a metadata field in the schema
    res = check_feature_compatibility(contract, ["f1", "rationale"])
    assert not res.passed
    assert any(v["check"] == "feature.role" for v in res.violations)


def test_feature_check_valid_features_pass():
    contract = make_contract(features=["f1", "f2"])
    res = check_feature_compatibility(contract, ["f1", "f2"])
    assert res.passed, res.to_dict()


# --------------------------------------------------------------------------- #
# Leakage probe (cheap shortcut heuristic)
# --------------------------------------------------------------------------- #
def test_leakage_probe_flags_single_dominant_feature():
    """A single perfect-leak feature that fully determines the label must be flagged
    as carrying >=80% importance (shortcut-gate failure path)."""
    contract = make_contract(features=["leak", "noise"], max_missing_fraction=1.0,
                             max_duplicate_fraction=1.0, min_class_balance_ratio=0.0)
    # label is 1 if leak >= 5 else 0; noise is random -> leak dominates importance
    rng = np.random.RandomState(0)
    rows = []
    for i in range(300):
        leak = 10.0 if rng.rand() > 0.5 else 1.0
        noise = rng.rand()
        lab = "ok" if leak >= 5.0 else "bad"
        from conftest import row
        rows.append(row(f"r{i}", lab, f"sess{i}", {"leak": leak, "noise": noise}))
    data = {"rows": rows}
    res = leakage_probe(data, contract, features=["leak", "noise"], seed=0)
    assert not res.passed, res.to_dict()
    assert res.code == "leakage.shortcut"
    assert res.checks["top_feature"] == "leak"
    assert res.checks["top_share"] >= 0.8
    assert any(v["check"] == "leakage.shortcut_feature" for v in res.violations)


def test_leakage_probe_passes_when_signal_distributed():
    """Two informative features share predictive load -> no single-feature shortcut."""
    contract = make_contract(features=["a", "b"], max_missing_fraction=1.0,
                             max_duplicate_fraction=1.0, min_class_balance_ratio=0.0)
    rng = np.random.RandomState(1)
    rows = []
    for i in range(300):
        a = rng.rand() * 10
        b = rng.rand() * 10
        lab = "ok" if (a + b) >= 10 else "bad"  # signal split across a and b
        from conftest import row
        rows.append(row(f"r{i}", lab, f"sess{i}", {"a": a, "b": b}))
    data = {"rows": rows}
    res = leakage_probe(data, contract, features=["a", "b"], seed=0)
    assert res.passed, res.to_dict()
    assert res.code != "leakage.shortcut"
    assert res.checks["top_share"] < 0.8


def test_leakage_probe_no_data_fails():
    contract = make_contract(features=["f1", "f2"])
    res = leakage_probe({"rows": []}, contract)
    assert not res.passed
    assert res.code == "leakage_probe.no_data"
