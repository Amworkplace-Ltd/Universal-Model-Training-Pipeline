"""Shared test fixtures: small contract builders and row factories.

These helpers construct minimal :class:`DatasetContract` / row-dict inputs so the
focused tests stay readable. They exercise the *real* production code paths in
``training_pipeline.contracts`` / ``.policy`` / ``.adapters`` / ``.promotion``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest

from training_pipeline.contracts import (
    DatasetContract,
    FieldSpec,
    LabelTaxonomy,
    LineageEntry,
    QualitySpec,
    SplitConstraints,
)
from training_pipeline.policy import DatasetPolicy, PromotionPolicy, GateSpec


# --------------------------------------------------------------------------- #
# Provisionance helpers
# --------------------------------------------------------------------------- #
def prov(source: str = "human", confidence: float = 1.0, reviewer: str = "alice",
         timestamp: str = "2024-01-01T00:00:00Z", rationale: str = "reviewed") -> Dict[str, Any]:
    return {
        "source": source,
        "confidence": confidence,
        "reviewer": reviewer,
        "timestamp": timestamp,
        "rationale": rationale,
    }


def _base_schema(features: List[str], label_field: str = "label",
                 group: Optional[str] = None, with_secret: bool = False,
                 with_pii: bool = False) -> List[FieldSpec]:
    schema: List[FieldSpec] = [
        FieldSpec(name="row_id", dtype="str", role="id", required=True, nullable=False),
    ]
    if group:
        schema.append(FieldSpec(name=group, dtype="str", role="group", required=True, nullable=False))
    for f in features:
        schema.append(FieldSpec(name=f, dtype="float", role="feature", nullable=True))
    if with_pii:
        schema.append(FieldSpec(name="ssn_dummy", dtype="str", role="metadata", pii=True))
    if with_secret:
        schema.append(FieldSpec(name="api_token", dtype="str", role="metadata", secret=True))
    schema.append(FieldSpec(name=label_field, dtype="str", role="label", required=True, nullable=False,
                           allowed_values=["ok", "bad"]))
    for p in ("source", "confidence", "reviewer", "timestamp", "rationale"):
        schema.append(FieldSpec(name=p, dtype="str", role="metadata"))
    return schema


def make_contract(
    *,
    features: List[str],
    label_field: str = "label",
    classes: Optional[List[str]] = None,
    group: Optional[str] = "session_id",
    stratify: Optional[str] = "label",
    no_overlap: Optional[List[str]] = None,
    with_secret: bool = False,
    with_pii: bool = False,
    pii_patterns: Optional[Dict[str, str]] = None,
    quality_overrides: Optional[Dict[str, Any]] = None,
    provenance_fields: Optional[List[str]] = None,
    label_conflict_allowed: bool = False,
    lineage: Optional[List[LineageEntry]] = None,
    min_class_balance_ratio: float = 0.1,
    max_missing_fraction: float = 0.3,
    max_duplicate_fraction: float = 0.1,
    ratios: Optional[Dict[str, float]] = None,
    seed: int = 0,
) -> DatasetContract:
    schema = _base_schema(features, label_field, group=group, with_secret=with_secret, with_pii=with_pii)
    quality = QualitySpec(
        require_provenance=True,
        provenance_fields=provenance_fields or ["source", "confidence", "reviewer", "timestamp", "rationale"],
        max_missing_fraction=max_missing_fraction,
        max_duplicate_fraction=max_duplicate_fraction,
        min_class_balance_ratio=min_class_balance_ratio,
        label_conflict_allowed=label_conflict_allowed,
        pii_columns=["ssn_dummy"] if with_pii else [],
        secret_columns=["api_token"] if with_secret else [],
        pii_patterns=pii_patterns or {},
    )
    split = SplitConstraints(
        group_by=group,
        stratify=stratify,
        no_overlap=no_overlap if no_overlap is not None else ([group] if group else []),
        ratios=ratios or {"train": 0.7, "validation": 0.15, "test": 0.15},
        seed=seed,
        min_classes_per_split=1,
    )
    if quality_overrides:
        for k, v in quality_overrides.items():
            setattr(quality, k, v)
    return DatasetContract(
        name="test_contract",
        version="1",
        schema=schema,
        label_taxonomy=LabelTaxonomy(field=label_field, classes=classes or ["ok", "bad"]),
        quality=quality,
        split=split,
        lineage=lineage if lineage is not None else [
            LineageEntry(source_type="source", source_ref="synthetic://test", version="1"),
            LineageEntry(source_type="reviewer", source_ref="label-team"),
        ],
        features=features,
    )


def row(row_id: str, label: str, group_val: str, feature_vals: Dict[str, float],
        extra: Optional[Dict[str, Any]] = None, label_field: str = "label",
        group: str = "session_id") -> Dict[str, Any]:
    r: Dict[str, Any] = {"row_id": row_id, group: group_val, label_field: label}
    r.update(feature_vals)
    r.update(prov())
    if extra:
        r.update(extra)
    return r


def good_dataset(n_per_group: int = 3, n_groups: int = 8, features: Optional[List[str]] = None
                 ) -> Dict[str, Any]:
    """A clean, valid, balanced, *group-label-disjoint* dataset.

    Each group (session_id) consistently carries ONE label, and labels alternate across
    groups so the overall dataset stays balanced. This guarantees no label-conflict and
    lets groups split cleanly without label leakage across splits.
    """
    features = features or ["f1", "f2"]
    rows: List[Dict[str, Any]] = []
    for g in range(n_groups):
        # whole group shares one label; alternate by group for balance
        lab = "ok" if g % 2 == 0 else "bad"
        for i in range(n_per_group):
            rows.append(row(
                row_id=f"r{g}_{i}",
                label=lab,
                group_val=f"sess{g}",
                feature_vals={f: float((g + i + k) % 5) for k, f in enumerate(features)},
            ))
    return {"rows": rows}
