"""Automatic dataset & model card generation from pipeline artifacts.

Cards are plain JSON (ADR-friendly metadata). They are built from the contract, the
validation/split artifacts, and the evaluation/promotion artifacts — never invented.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .contracts import DatasetContract


def dataset_card(
    contract: DatasetContract,
    quality_artifact: Optional[Dict[str, Any]] = None,
    split_artifact: Optional[Dict[str, Any]] = None,
    leakage_artifact: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    qu = (quality_artifact or {}).get("result", {}).get("checks", {})
    sp = (split_artifact or {}).get("checks", {})
    return {
        "card_type": "dataset",
        "name": contract.name,
        "version": contract.version,
        "description": contract.description,
        "schema": [f.to_dict() for f in contract.schema],
        "label_taxonomy": contract.label_taxonomy.to_dict(),
        "features": contract.feature_fields,
        "lineage": [e.to_dict() for e in contract.lineage],
        "sensitive_data_handling": {
            "pii_columns": contract.quality.pii_columns,
            "secret_columns": contract.quality.secret_columns,
            "pii_patterns": contract.quality.pii_patterns,
        },
        "split_constraints": contract.split.to_dict(),
        "quality_summary": {
            "n_rows": qu.get("n_rows"),
            "missing_fractions": qu.get("missing_fractions"),
            "class_counts": qu.get("class_counts"),
            "class_balance_ratio": qu.get("class_balance_ratio"),
            "duplicate_fraction": qu.get("duplicate_fraction"),
            "pii_scan_hits": qu.get("pii_scan_hits"),
        },
        "split_summary": {
            "sizes": sp.get("sizes"),
            "seed": sp.get("seed"),
            "group_by": sp.get("group_by"),
            "stratify": sp.get("stratify"),
        },
        "leakage_probe": (leakage_artifact or {}).get("result", {}).get("checks"),
        "intended_use": "",
        "limitations": "See quality_summary and split/candidate gate results.",
    }


def model_card(
    contract: DatasetContract,
    evaluation: Dict[str, Any],
    seed_result: Optional[Dict[str, Any]] = None,
    promotion_artifact: Optional[Dict[str, Any]] = None,
    trainer_name: str = "logistic_baseline",
    modality: str = "tabular",
) -> Dict[str, Any]:
    prom = (promotion_artifact or {}).get("result", {})
    return {
        "card_type": "model",
        "modality": modality,
        "trainer": trainer_name,
        "dataset": {"name": contract.name, "version": contract.version},
        "features": evaluation.get("features"),
        "metrics": evaluation.get("metrics"),
        "outcome": evaluation.get("outcome"),
        "calibration": evaluation.get("calibration"),
        "seed_uncertainty": (seed_result or {}).get("seed_uncertainty"),
        "classes": evaluation.get("classes"),
        "promotion": {
            "status": prom.get("status"),
            "code": prom.get("code"),
            "n_gate_violations": len(prom.get("violations", [])),
            "gates": (prom.get("checks", {}) or {}).get("gates"),
        },
        "intended_use": "",
        "limitations": "Generated from evaluation data only; not fit for high-stakes deployment without review.",
    }
