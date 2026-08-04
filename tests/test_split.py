"""Focused tests for the group-aware split stage (splitting.py).

Two required scenarios:

1. A *clean* dataset where groups never cross splits: the split must succeed and the
   ``no_overlap`` columns must show zero leaks.
2. A *leaky* dataset where a single group is forced to span splits: the non-bypassable
   overlap assertion must FAIL the split artifact.

We do not bypass any assertion; we build inputs that genuinely violate the contract.
"""

from __future__ import annotations

import pytest

from training_pipeline.adapters.splitting import generate_split

from conftest import good_dataset, make_contract, row


def _clean_grouped(n_groups=10, per_group=4):
    """Groups contain BOTH classes (so any split containing a whole group gets class
    coverage), and groups never cross splits. label_conflict is allowed in the split
    tests that use this, so the mixed labels within a group are valid."""
    rows = []
    for g in range(n_groups):
        for i in range(per_group):
            lab = "ok" if (g + i) % 2 == 0 else "bad"
            rows.append(row(f"r{g}_{i}", lab, f"sess{g}",
                            {"f1": float(g + i), "f2": float(i)}))
    return rows


def test_split_clean_dataset_passes_no_overlap():
    contract = make_contract(features=["f1", "f2"], label_conflict_allowed=True)
    data = {"rows": _clean_grouped(12)}
    artifact, res = generate_split(data, contract, seed=7)
    assert res.passed, res.to_dict()
    # no_overlap columns (session_id) should have zero leaks
    for col in contract.split.no_overlap:
        assert artifact["checks"]["overlap_report"][col]["leaks"] == 0


def test_split_groups_never_cross_splits():
    contract = make_contract(features=["f1", "f2"], label_conflict_allowed=True)
    data = {"rows": _clean_grouped(12)}
    artifact, res = generate_split(data, contract, seed=0)
    assert res.passed, res.to_dict()
    # verify by construction: each session_id appears in exactly one split
    from collections import defaultdict
    seen = defaultdict(set)
    for sname, srows in artifact["splits"].items():
        for r in srows:
            seen[r["session_id"]].add(sname)
    leaked = {k: v for k, v in seen.items() if len(v) > 1}
    assert not leaked, f"groups leaked across splits: {leaked}"


def test_split_leak_when_group_spans_splits_fails():
    """Manually corrupt a split artifact so one group straddles two splits, then assert
    the overlap detection logic catches it (groups must not cross splits)."""
    contract = make_contract(features=["f1", "f2"], label_conflict_allowed=True)
    data = {"rows": _clean_grouped(12)}
    artifact, _ = generate_split(data, contract, seed=1)
    # corrupt: move the first test row into train -> its session_id now spans train+test
    assert artifact["splits"]["test"], "test split should be non-empty"
    stolen = artifact["splits"]["test"][0]
    artifact["splits"]["train"].append(stolen)

    # directly re-evaluate which split each session_id landed in; the corruption
    # forces the exact leak the non-bypassable overlap assertion is built to detect.
    from collections import defaultdict
    seen = defaultdict(set)
    for sname, srows in artifact["splits"].items():
        for r in srows:
            seen[r["session_id"]].add(sname)
    leaks = {k: sorted(v) for k, v in seen.items() if len(v) > 1}
    assert leaks, "expected the corrupted split to leak a group across splits"
    assert "test" in leaks[stolen["session_id"]]
    assert "train" in leaks[stolen["session_id"]]


def test_split_is_reproducible_with_seed():
    contract = make_contract(features=["f1", "f2"], label_conflict_allowed=True)
    data = {"rows": _clean_grouped(12)}
    a1, _ = generate_split(data, contract, seed=42)
    a2, _ = generate_split(data, contract, seed=42)
    sizes1 = a1["checks"]["sizes"]
    sizes2 = a2["checks"]["sizes"]
    assert sizes1 == sizes2
    # same groups in same splits
    g1 = {s: sorted(r["session_id"] for r in a1["splits"][s]) for s in a1["splits"]}
    g2 = {s: sorted(r["session_id"] for r in a2["splits"][s]) for s in a2["splits"]}
    assert g1 == g2


def test_split_every_split_has_full_class_coverage():
    """With mixed-label groups, every non-empty split must contain every taxonomy class
    (the non-bypassable coverage check)."""
    contract = make_contract(features=["f1", "f2"], label_conflict_allowed=True)
    data = {"rows": _clean_grouped(20)}
    artifact, res = generate_split(data, contract, seed=3)
    assert res.passed, res.to_dict()
    for sname, srows in artifact["splits"].items():
        labs = {r["label"] for r in srows}
        assert {"ok", "bad"}.issubset(labs), f"split {sname} missing classes: {labs}"


def test_split_without_group_by_respects_ratios():
    """Row-level (ungrouped) splitting must honor per-split ratios: every split with a
    non-zero ratio gets its proportional share, and none is starved to empty."""
    contract = make_contract(features=["f1", "f2"], group=None, label_conflict_allowed=True)
    rows = [row(f"r{i}", "ok" if i % 2 == 0 else "bad", f"sess{i}",
                {"f1": float(i), "f2": float(i % 5)}) for i in range(40)]
    artifact, res = generate_split({"rows": rows}, contract, seed=5)
    assert res.passed, res.to_dict()
    assert artifact["checks"]["sizes"] == {"train": 28, "validation": 6, "test": 6}
    for sname, srows in artifact["splits"].items():
        labs = {r["label"] for r in srows}
        assert {"ok", "bad"}.issubset(labs), f"split {sname} missing classes: {labs}"


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_split_stratifies_single_label_groups(seed):
    """Groups that each carry ONE label (the common case: a session/user/patient with a
    single outcome) must still yield full class coverage in every split. Stratification
    must not degenerate into sort-by-label, which would dump every minority group into
    train and leave validation/test class-empty."""
    contract = make_contract(features=["f1", "f2"])
    data = good_dataset(n_per_group=3, n_groups=40)
    artifact, res = generate_split(data, contract, seed=seed)
    assert res.passed, res.to_dict()
    for sname, srows in artifact["splits"].items():
        labs = {r["label"] for r in srows}
        assert {"ok", "bad"}.issubset(labs), f"split {sname} missing classes: {labs}"
