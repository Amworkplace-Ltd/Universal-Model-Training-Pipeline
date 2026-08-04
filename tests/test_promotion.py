"""Focused tests for the non-bypassable promotion gate (promotion.py).

The promotion gate must REFUSE registration whenever a configured gate fails. These
tests drive each refusal path directly against :func:`gate_check` with a hand-built
evaluation artifact and a :class:`PromotionPolicy`. No override/skip mechanism is
exercised — none exists.
"""

from __future__ import annotations

from training_pipeline.policy import PromotionPolicy, GateSpec
from training_pipeline.promotion import gate_check

from conftest import make_contract


def _good_evaluation(accuracy=0.8, recall=0.7, fn=1, calibration_gap=0.05, classes=None,
                     fp=0):
    return {
        "metrics": {"accuracy": accuracy, "precision_macro": 0.7, "recall_macro": recall, "f1_macro": 0.7},
        "outcome": {"pos_label": "ok", "neg_label": "bad", "false_positives": fp,
                     "false_negatives": fn, "n_test": 20},
        "classes": classes or ["ok", "bad"],
        "calibration": {"bins": [], "max_abs_conf_accuracy_gap": calibration_gap},
        "seed": 1,
        "features": ["f1", "f2"],
    }


def _seed_result(std=0.05):
    return {"seed_uncertainty": {"accuracy_std": std, "accuracy_mean": 0.8, "n_seeds": 3}}


def _basic_policy(**kw):
    gates = kw.pop("gates", [
        GateSpec(name="min_accuracy", metric="metrics.accuracy", op=">=", threshold=0.5),
        GateSpec(name="max_fn", metric="outcome.false_negatives", op="<", threshold=5),
        GateSpec(name="min_recall", metric="metrics.recall_macro", op=">=", threshold=0.4),
    ])
    return PromotionPolicy(
        gates=gates,
        required_lineage=kw.pop("required_lineage", ["source", "reviewer"]),
        calibration_required=kw.pop("calibration_required", True),
        seed_uncertainty_max=kw.pop("seed_uncertainty_max", 0.2),
        latency_p99_max_ms=kw.pop("latency_p99_max_ms", 200),
        memory_max_mb=kw.pop("memory_max_mb", 2048),
        cost_per_1k_max=kw.pop("cost_per_1k_max", 0.5),
        **kw,
    )


def test_promotion_passes_when_all_gates_satisfied():
    contract = make_contract(features=["f1", "f2"])
    policy = _basic_policy()
    ev = _good_evaluation()
    res = gate_check(ev, contract, policy, seed_result=_seed_result(),
                     latency_p99_ms=50, memory_mb=512, cost_per_1k=0.1)
    assert res.passed, res.to_dict()
    assert res.code != "promotion.failed"


def test_promotion_refuses_on_metric_below_threshold():
    contract = make_contract(features=["f1", "f2"])
    policy = _basic_policy()
    ev = _good_evaluation(accuracy=0.2)  # below 0.5 threshold
    res = gate_check(ev, contract, policy, seed_result=_seed_result(),
                     latency_p99_ms=50, memory_mb=512, cost_per_1k=0.1)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "promotion.gate.failed" in codes


def test_promotion_refuses_on_required_metric_missing():
    contract = make_contract(features=["f1", "f2"])
    policy = _basic_policy()
    ev = _good_evaluation()
    del ev["metrics"]["recall_macro"]  # min_recall gate required -> missing -> FAIL
    res = gate_check(ev, contract, policy, seed_result=_seed_result(),
                     latency_p99_ms=50, memory_mb=512, cost_per_1k=0.1)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "promotion.gate.missing_metric" in codes


def test_promotion_refuses_on_required_lineage_missing():
    contract = make_contract(features=["f1", "f2"], lineage=[])
    policy = _basic_policy(required_lineage=["source", "reviewer"])
    ev = _good_evaluation()
    res = gate_check(ev, contract, policy, seed_result=_seed_result(),
                     latency_p99_ms=50, memory_mb=512, cost_per_1k=0.1)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "promotion.lineage.missing" in codes


def test_promotion_refuses_on_calibration_missing_when_required():
    contract = make_contract(features=["f1", "f2"])
    policy = _basic_policy(calibration_required=True)
    ev = _good_evaluation()
    ev["calibration"] = {}  # gap absent
    res = gate_check(ev, contract, policy, seed_result=_seed_result(),
                     latency_p99_ms=50, memory_mb=512, cost_per_1k=0.1)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "promotion.calibration.missing" in codes


def test_promotion_refuses_on_seed_uncertainty_exceeded():
    contract = make_contract(features=["f1", "f2"])
    policy = _basic_policy(seed_uncertainty_max=0.05)
    ev = _good_evaluation()
    res = gate_check(ev, contract, policy, seed_result=_seed_result(std=0.5),
                     latency_p99_ms=50, memory_mb=512, cost_per_1k=0.1)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "promotion.seed_uncertainty.exceeded" in codes


def test_promotion_refuses_on_latency_exceeded():
    contract = make_contract(features=["f1", "f2"])
    policy = _basic_policy(latency_p99_max_ms=100)
    ev = _good_evaluation()
    res = gate_check(ev, contract, policy, seed_result=_seed_result(),
                     latency_p99_ms=500, memory_mb=512, cost_per_1k=0.1)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "promotion.latency.exceeded" in codes


def test_promotion_refuses_on_memory_exceeded():
    contract = make_contract(features=["f1", "f2"])
    policy = _basic_policy(memory_max_mb=256)
    ev = _good_evaluation()
    res = gate_check(ev, contract, policy, seed_result=_seed_result(),
                     latency_p99_ms=50, memory_mb=1024, cost_per_1k=0.1)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "promotion.memory.exceeded" in codes


def test_promotion_refuses_on_cost_exceeded():
    contract = make_contract(features=["f1", "f2"])
    policy = _basic_policy(cost_per_1k_max=0.05)
    ev = _good_evaluation()
    res = gate_check(ev, contract, policy, seed_result=_seed_result(),
                     latency_p99_ms=50, memory_mb=512, cost_per_1k=0.5)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "promotion.cost.exceeded" in codes


def test_promotion_refuses_on_coverage_classes_missing():
    contract = make_contract(features=["f1", "f2"], classes=["ok", "bad"])
    policy = _basic_policy()
    ev = _good_evaluation(classes=["ok"])  # 'bad' missing from evaluation
    res = gate_check(ev, contract, policy, seed_result=_seed_result(),
                     latency_p99_ms=50, memory_mb=512, cost_per_1k=0.1)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "promotion.coverage.classes_missing" in codes


def test_promotion_refuses_on_too_many_false_negatives():
    contract = make_contract(features=["f1", "f2"])
    policy = _basic_policy(gates=[
        GateSpec(name="max_fn", metric="outcome.false_negatives", op="<", threshold=5),
    ], calibration_required=False, seed_uncertainty_max=None,
        latency_p99_max_ms=None, memory_max_mb=None, cost_per_1k_max=None,
        required_lineage=["source", "reviewer"])
    ev = _good_evaluation(fn=10)  # exceeds threshold of 5
    res = gate_check(ev, contract, policy, seed_result=_seed_result(),
                     latency_p99_ms=None, memory_mb=None, cost_per_1k=None)
    assert not res.passed
    codes = [v["check"] for v in res.violations]
    assert "promotion.gate.failed" in codes


def test_frontier_proposal_is_advisory_and_cannot_satisfy_gate():
    """A frontier review proposal is recorded as advisory metadata only; even with a
    failing metric, attaching a proposal does NOT turn a refusal into a pass."""
    contract = make_contract(features=["f1", "f2"])
    policy = _basic_policy()
    ev = _good_evaluation(accuracy=0.2)  # fails min_accuracy
    res = gate_check(
        ev, contract, policy, seed_result=_seed_result(),
        latency_p99_ms=50, memory_mb=512, cost_per_1k=0.1,
        frontier_proposal={"suggested_label": "ok", "rationale": "frontier says ok"},
    )
    assert not res.passed  # proposal did not rescue the gate
    advisories = res.checks["advisories"]
    assert advisories and advisories[0]["advisory"] is True
    assert advisories[0]["note"].startswith("frontier model proposal is advisory only")
