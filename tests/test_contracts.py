"""Focused tests for the contract ``validate`` stage (validation.py).

Covers the good-dataset pass path and each individual failure mode required by the
task: missingness, duplicates, class balance, label conflict, PII content scan, and
secret-column presence. None of these tests weaken any check — they construct inputs
that *should* fail and assert the production code rejects them.
"""

from __future__ import annotations

import copy

from training_pipeline.adapters.validation import validate_dataset

from conftest import make_contract, prov, good_dataset, row


# --------------------------------------------------------------------------- #
# Pass path
# --------------------------------------------------------------------------- #
def test_validate_clean_dataset_passes():
    contract = make_contract(features=["f1", "f2"])
    data = good_dataset(n_groups=10, n_per_group=4)
    res = validate_dataset(data, contract)
    assert res.passed, res.to_dict()
    assert res.status == "ok"
    assert res.checks["n_rows"] == 40


def test_validate_no_rows_fails():
    contract = make_contract(features=["f1"])
    # no "rows" key at all -> None -> contract.no_data
    res = validate_dataset({}, contract)
    assert not res.passed
    assert res.code == "contract.no_data"


def test_validate_empty_rows_list_fails():
    contract = make_contract(features=["f1"])
    res = validate_dataset({"rows": []}, contract)
    # empty row list is not None; jage/lineage-empty checks cause violation(s)
    assert not res.passed


# --------------------------------------------------------------------------- #
# Missingness
# --------------------------------------------------------------------------- #
def test_validate_missingness_fails_over_threshold():
    contract = make_contract(features=["f1", "f2"], max_missing_fraction=0.3)
    data = good_dataset(n_groups=10, n_per_group=4)
    # blank out `row_id` (a non-nullable required field) on >30% of rows -> triggers
    # the missing-fraction gate, which only applies to non-nullable fields.
    rows = data["rows"]
    for i in range(0, 15):  # 15/40 = 0.375 > 0.3
        rows[i]["row_id"] = ""
    res = validate_dataset(data, contract)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "quality.missing_fraction" in codes


def test_validate_missingness_under_threshold_passes():
    contract = make_contract(features=["f1", "f2"], max_missing_fraction=0.3)
    data = good_dataset(n_groups=10, n_per_group=4)
    rows = data["rows"]
    # blank a non-nullable field, but on only 8/40 = 0.2 <= 0.3 -> under threshold, passes
    for i in range(0, 8):
        rows[i]["row_id"] = ""
    res = validate_dataset(data, contract)
    assert res.passed, res.to_dict()


# --------------------------------------------------------------------------- #
# Duplicates
# --------------------------------------------------------------------------- #
def test_validate_duplicates_fail_over_threshold():
    contract = make_contract(features=["f1", "f2"], max_duplicate_fraction=0.1)
    data = good_dataset(n_groups=10, n_per_group=4)
    # duplicate 8 full rows out of 40 -> 0.2 > 0.1
    rows = data["rows"]
    for i in range(8):
        rows.append(copy.deepcopy(rows[i]))
    res = validate_dataset(data, contract)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "quality.duplicate_fraction" in codes


# --------------------------------------------------------------------------- #
# Class balance
# --------------------------------------------------------------------------- #
def test_validate_class_imbalance_fails():
    contract = make_contract(features=["f1", "f2"], min_class_balance_ratio=0.4)
    rows = []
    # 36 'ok' vs 4 'bad' => ratio 4/36 = 0.111 < 0.4
    for i in range(36):
        rows.append(row(f"ok{i}", "ok", "gA", {"f1": float(i), "f2": float(i)}))
    for i in range(4):
        rows.append(row(f"bad{i}", "bad", "gB", {"f1": float(i), "f2": float(i)}))
    res = validate_dataset({"rows": rows}, contract)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "quality.class_imbalance" in codes


def test_validate_unknown_label_fails_taxonomy():
    contract = make_contract(features=["f1", "f2"], classes=["ok", "bad"])
    data = good_dataset()
    data["rows"][0]["label"] = "unknown_class"
    res = validate_dataset(data, contract)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "taxonomy.unknown_label" in codes


# --------------------------------------------------------------------------- #
# Label conflicts across grouping keys
# --------------------------------------------------------------------------- #
def test_validate_label_conflict_within_group_fails():
    contract = make_contract(features=["f1", "f2"], group="session_id", label_conflict_allowed=False)
    rows = []
    # same session_id gets both 'ok' and 'bad'
    rows.append(row("a1", "ok", "sessX", {"f1": 1.0, "f2": 1.0}))
    rows.append(row("a2", "bad", "sessX", {"f1": 2.0, "f2": 2.0}))
    rows.append(row("a3", "ok", "sessY", {"f1": 1.0, "f2": 1.0}))
    rows.append(row("a4", "ok", "sessY", {"f1": 2.0, "f2": 2.0}))
    res = validate_dataset({"rows": rows}, contract)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "quality.label_conflict" in codes


def test_validate_label_conflict_allowed_passes_when_configured():
    contract = make_contract(features=["f1", "f2"], group="session_id", label_conflict_allowed=True)
    rows = []
    rows.append(row("a1", "ok", "sessX", {"f1": 1.0, "f2": 1.0}))
    rows.append(row("a2", "bad", "sessX", {"f1": 2.0, "f2": 2.0}))
    rows.append(row("a3", "ok", "sessY", {"f1": 1.0, "f2": 1.0}))
    rows.append(row("a4", "ok", "sessY", {"f1": 2.0, "f2": 2.0}))
    res = validate_dataset({"rows": rows}, contract)
    codes = [v["check"] for v in res.violations]
    assert "quality.label_conflict" not in codes


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def test_validate_missing_provenance_field_fails():
    contract = make_contract(features=["f1", "f2"])
    data = good_dataset()
    # strip reviewer from every row
    for r in data["rows"]:
        r.pop("reviewer", None)
    res = validate_dataset(data, contract)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "provenance.missing_fields" in codes


def test_validate_unallowed_source_fails():
    contract = make_contract(features=["f1", "f2"])
    data = good_dataset()
    for r in data["rows"]:
        r["source"] = "crowdsource"  # not in allowed_sources [human,llm,heuristic]
    res = validate_dataset(data, contract)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "provenance.unallowed_source" in codes


def test_validate_confidence_below_floor_fails():
    contract = make_contract(features=["f1", "f2"])
    contract.label_taxonomy.min_confidence_by_source = {"llm": 0.7}
    data = good_dataset()
    for r in data["rows"]:
        r["source"] = "llm"
        r["confidence"] = 0.3  # below floor 0.7
    res = validate_dataset(data, contract)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "provenance.confidence_below_floor" in codes


# --------------------------------------------------------------------------- #
# PII content scan + secret-column presence
# --------------------------------------------------------------------------- #
def test_validate_pii_content_scan_fails():
    contract = make_contract(
        features=["f1", "f2"], with_pii=True,
        pii_patterns={"ssn_dummy": r"^\d{3}-\d{2}-\d{4}$"},
    )
    data = good_dataset()
    # ssn_dummy column is metadata/pii; insert a matching SSN into some rows
    for r in data["rows"][:5]:
        r["ssn_dummy"] = "123-45-6789"
    res = validate_dataset(data, contract)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "pii.content_match" in codes


def test_validate_pii_content_scan_no_match_passes():
    contract = make_contract(
        features=["f1", "f2"], with_pii=True,
        pii_patterns={"ssn_dummy": r"^\d{3}-\d{2}-\d{4}$"},
    )
    data = good_dataset()
    for r in data["rows"]:
        r["ssn_dummy"] = "REDACTED"  # does not match the SSN regex
    res = validate_dataset(data, contract)
    assert res.passed, res.to_dict()


def test_validate_secret_column_present_fails():
    contract = make_contract(features=["f1", "f2"], with_secret=True)
    data = good_dataset()
    for r in data["rows"]:
        r["api_token"] = "sk-secret-abc"
    res = validate_dataset(data, contract)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "secret.column_present" in codes


def test_validate_pii_column_marked_as_feature_fails():
    contract = make_contract(features=["f1", "f2"], with_pii=True)
    # force the pii column to be a feature role to trigger the pii.feature_role check
    for f in contract.schema:
        if f.name == "ssn_dummy":
            f.role = "feature"
    data = good_dataset()
    for r in data["rows"]:
        r["ssn_dummy"] = "REDACTED"
    res = validate_dataset(data, contract)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "pii.feature_role" in codes


# --------------------------------------------------------------------------- #
# Lineage
# --------------------------------------------------------------------------- #
def test_validate_no_lineage_fails():
    contract = make_contract(features=["f1", "f2"], lineage=[])
    data = good_dataset()
    res = validate_dataset(data, contract)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "lineage.empty" in codes


# --------------------------------------------------------------------------- #
# DatasetPolicy -> DatasetContract materialization
# --------------------------------------------------------------------------- #
def test_dataset_policy_materializes_to_contract():
    from training_pipeline.policy import DatasetPolicy
    yaml_text = """
name: from_yaml
version: "2"
schema:
- {name: f1, dtype: float, role: feature}
- {name: label, dtype: str, role: label, allowed_values: ["ok","bad"]}
features: [f1]
label_taxonomy:
  field: label
  classes: ["ok","bad"]
lineage:
- {source_type: source, source_ref: "synthetic://x"}
"""
    policy = DatasetPolicy.from_yaml(yaml_text)
    contract = policy.to_contract()
    assert contract.name == "from_yaml"
    assert contract.version == "2"
    assert contract.feature_fields == ["f1"]
    assert contract.label_taxonomy.classes == ["ok", "bad"]
    assert contract.lineage[0].source_type == "source"
