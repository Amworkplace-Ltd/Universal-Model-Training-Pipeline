"""Evaluation outcome semantics: FP/FN positive-class inference.

Found by running a real corpus (attack/benign labels) through the pipeline: the
original marker list could resolve pos_label == neg_label, silently emit FP=FN=0,
and let a required max-FN gate pass vacuously. These tests pin the fixed contract:

* common safety vocabularies resolve (attack/benign, ok/bad);
* unresolvable vocabularies yield ``None`` counts, which a required FN gate treats
  as a missing metric -> FAIL (refusal, never a vacuous pass).
"""

from __future__ import annotations

from training_pipeline.adapters.tabular import (
    LogisticBaselineTrainer,
    evaluate_candidate,
)
from training_pipeline.policy import PromotionPolicy, GateSpec
from training_pipeline.promotion import gate_check

from conftest import make_contract, row


def _splits_for(labels, n_groups=12, per_group=4):
    """Tiny train/test splits with two separable classes named ``labels``."""
    lo, hi = labels
    rows = []
    for g in range(n_groups):
        lab = lo if g % 2 == 0 else hi
        base = 0.0 if lab == lo else 10.0
        for i in range(per_group):
            rows.append(row(f"r{g}_{i}", lab, f"sess{g}",
                            {"f1": base + i * 0.1, "f2": float(i)}))
    cut = n_groups * per_group * 3 // 4
    return {"splits": {"train": rows[:cut], "test": rows[cut:]}}


def _evaluate(labels):
    splits = _splits_for(labels)
    model = LogisticBaselineTrainer().train(splits, ["f1", "f2"], seed=0)
    return evaluate_candidate(model, splits, seed=0)


def test_outcome_resolves_attack_benign():
    ev = _evaluate(("benign", "attack"))
    out = ev["outcome"]
    assert out["pos_label"] == "attack"
    assert out["neg_label"] == "benign"
    assert isinstance(out["false_positives"], int)
    assert isinstance(out["false_negatives"], int)


def test_outcome_resolves_ok_bad():
    ev = _evaluate(("ok", "bad"))
    out = ev["outcome"]
    assert out["pos_label"] == "bad"
    assert out["neg_label"] == "ok"
    assert isinstance(out["false_negatives"], int)


def test_outcome_indeterminate_labels_yield_none_counts():
    ev = _evaluate(("alpha", "beta"))
    out = ev["outcome"]
    assert out["false_positives"] is None
    assert out["false_negatives"] is None
    assert out.get("indeterminate")


def test_required_fn_gate_fails_when_outcome_indeterminate():
    """A required FN gate must FAIL (missing metric), never pass on a phantom 0."""
    ev = _evaluate(("alpha", "beta"))
    contract = make_contract(features=["f1", "f2"], classes=["alpha", "beta"])
    policy = PromotionPolicy(
        gates=[GateSpec(name="max_fn", metric="outcome.false_negatives", op="<",
                        threshold=1000, required=True)],
        required_lineage=[],
    )
    res = gate_check(ev, contract, policy)
    assert not res.passed
    assert any(v["check"] == "promotion.gate.missing_metric" for v in res.violations)
