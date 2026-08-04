"""Seed-uncertainty realism + calibration-gap gating.

Real-corpus dogfooding showed two soft spots:

1. ``execute_candidates`` trained on the SAME split for every seed, so convex models
   (deterministic optimum) reported accuracy_std == 0.0 — the seed-uncertainty gate
   measured nothing. With ``data`` supplied it must re-split per seed so the spread
   includes partition variance.
2. ``calibration_required`` only checked presence of a gap value. ``calibration_gap_max``
   must bound the value itself, fail-closed when absent.
"""

from __future__ import annotations

from training_pipeline.adapters import get_adapter
from training_pipeline.adapters.tabular import execute_candidates
from training_pipeline.policy import PromotionPolicy, GateSpec
from training_pipeline.promotion import gate_check
from training_pipeline.adapters.splitting import generate_split

from conftest import make_contract, row


def _noisy_grouped_rows(n_groups=30, per_group=4):
    """Single-label groups, partially separable features: different test partitions
    should produce different accuracies."""
    rows = []
    for g in range(n_groups):
        lab = "ok" if g % 2 == 0 else "bad"
        for i in range(per_group):
            f1 = (g % 7) / 7.0 + (0.35 if lab == "ok" else 0.0)
            rows.append(row(f"r{g}_{i}", lab, f"sess{g}", {"f1": f1, "f2": float(i % 3)}))
    return {"rows": rows}


def _trainer_evaluator():
    return get_adapter("training", "logistic_baseline"), get_adapter("evaluation", "evaluator")


def test_seed_uncertainty_is_nonzero_when_resplitting_per_seed():
    contract = make_contract(features=["f1", "f2"])
    data = _noisy_grouped_rows()
    split, res = generate_split(data, contract, seed=0)
    assert res.passed, res.to_dict()
    trainer, evaluator = _trainer_evaluator()
    out = execute_candidates(split, contract, ["f1", "f2"], trainer, evaluator,
                             seeds=[1, 2, 3], data=data)
    assert out["seed_uncertainty"]["n_seeds"] == 3
    assert out["seed_uncertainty"]["accuracy_std"] > 0.0, (
        "per-seed re-splits must produce partition variance; std==0 means the same "
        "split was reused for every seed"
    )
    assert [p.get("split_seed") for p in out["per_seed"]] == [1, 2, 3]


def test_seed_execution_without_data_reuses_fixed_split():
    """Back-compat: without ``data`` the provided split is reused (convex model ->
    identical evaluations)."""
    contract = make_contract(features=["f1", "f2"])
    data = _noisy_grouped_rows()
    split, _ = generate_split(data, contract, seed=0)
    trainer, evaluator = _trainer_evaluator()
    out = execute_candidates(split, contract, ["f1", "f2"], trainer, evaluator, seeds=[1, 2, 3])
    assert out["seed_uncertainty"]["accuracy_std"] == 0.0


def _policy(**kw):
    return PromotionPolicy(gates=[], required_lineage=[], **kw)


def _eval_with_gap(gap):
    ev = {"metrics": {"accuracy": 0.9}, "outcome": {}, "classes": ["ok", "bad"]}
    if gap is not None:
        ev["calibration"] = {"bins": [], "max_abs_conf_accuracy_gap": gap}
    return ev


def test_calibration_gap_above_ceiling_refuses():
    contract = make_contract(features=["f1", "f2"])
    res = gate_check(_eval_with_gap(0.44), contract, _policy(calibration_gap_max=0.1))
    assert not res.passed
    assert any(v["check"] == "promotion.calibration.gap_exceeded" for v in res.violations)


def test_calibration_gap_within_ceiling_passes():
    contract = make_contract(features=["f1", "f2"])
    res = gate_check(_eval_with_gap(0.05), contract, _policy(calibration_gap_max=0.1))
    assert res.passed, res.to_dict()


def test_calibration_gap_ceiling_fails_closed_when_gap_absent():
    contract = make_contract(features=["f1", "f2"])
    res = gate_check(_eval_with_gap(None), contract, _policy(calibration_gap_max=0.1))
    assert not res.passed
    assert any(v["check"] == "promotion.calibration.missing" for v in res.violations)
