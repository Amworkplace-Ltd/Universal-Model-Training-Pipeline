"""End-to-end Pipeline.run() integration test.

Drives the orchestrator (load -> validate -> split -> probe -> train -> evaluate ->
gate_check) on a clean dataset to confirm artifacts/cards are emitted and promotion
is decided. Then a deliberately-failing contract confirms the pipeline refuses
promotion and short-circuits.
"""

from __future__ import annotations

import json

from training_pipeline.pipeline import Pipeline
from training_pipeline.policy import PromotionPolicy, GateSpec

from conftest import make_contract, row


def _mixed_grouped_dataset(n_groups=20, per_group=6):
    """Each group contains both classes -> every non-empty split gets full class coverage
    (passes the non-bypassable coverage check) while groups never cross splits."""
    rows = []
    for g in range(n_groups):
        for i in range(per_group):
            lab = "ok" if (g + i) % 2 == 0 else "bad"
            rows.append(row(f"r{g}_{i}", lab, f"sess{g}",
                            {"f1": float(g + i), "f2": float(i)}))
    return rows


def _promotion_policy():
    return PromotionPolicy(
        gates=[
            GateSpec(name="min_acc", metric="metrics.accuracy", op=">=", threshold=0.0),
            GateSpec(name="min_recall", metric="metrics.recall_macro", op=">=", threshold=0.0),
            GateSpec(name="max_fn", metric="outcome.false_negatives", op="<", threshold=100),
        ],
        required_lineage=["source", "reviewer"],
        calibration_required=True,
        seed_uncertainty_max=1.0,
        latency_p99_max_ms=1000,
        memory_max_mb=4096,
        cost_per_1k_max=10.0,
    )


def test_pipeline_run_emits_artifacts_and_cards(tmp_path):
    # mixed-label groups so the split coverage gate passes; conflicts allowed per group
    contract = make_contract(features=["f1", "f2"], label_conflict_allowed=True,
                             max_missing_fraction=1.0, max_duplicate_fraction=1.0)
    rows = _mixed_grouped_dataset()
    p = tmp_path / "data.jsonl"
    with open(p, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    pipe = Pipeline()
    out = pipe.run(
        str(p), contract, _promotion_policy(),
        seed=0, seeds=[1, 2, 3],
        latency_p99_ms=50, memory_mb=512, cost_per_1k=0.1,
    )
    # all required artifact stages present
    for stage in ["load", "validate", "split", "feature_check", "leakage_probe",
                  "candidates", "gate_check"]:
        assert stage in out["artifacts"], f"missing artifact: {stage}"
    assert out["dataset_card"] is not None
    assert out["model_card"] is not None
    assert isinstance(out["promoted"], bool)
    # the contract-validated path should proceed past validation
    assert out["artifacts"]["validate"]["result"]["status"] == "ok"
    # split must have succeeded (no overlap leak)
    assert out["artifacts"]["split"]["result"]["status"] == "ok"


def test_pipeline_refuses_promotion_on_validation_failure(tmp_path):
    contract = make_contract(features=["f1", "f2"], lineage=[])  # empty lineage -> fail
    rows = _mixed_grouped_dataset()
    p = tmp_path / "data.jsonl"
    with open(p, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    pipe = Pipeline()
    out = pipe.run(str(p), contract, _promotion_policy(), seed=0)
    assert out["artifacts"]["validate"]["result"]["status"] == "failed"
    assert out["promoted"] is False
    assert out["artifacts"]["gate_check"]["result"]["code"] == "promotion.failed"
