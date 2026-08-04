"""Canonical dataset contract.

A *dataset contract* is the versioned agreement about what an ingestion adapter must
deliver to the pipeline. It captures:

* the column/field ``schema`` (name, dtype, role, required, nullable, pii markers);
* the ``label_taxonomy`` (allowed label values, their human-readable names, and the
  quality tier each may come from);
* ``quality`` / ``provenance`` fields (source, confidence, reviewer, timestamp,
  rationale) attachable to each row and required at validation time;
* sensitive-data handling (PII and secret detection configuration);
* ``grouping_keys`` used for group-aware splits;
* ``split`` constraints (ratios, stratify targets, no-overlap assertions);
* ``lineage`` entries describing where the dataset came from.

Contracts are dataclass-based so they can be loaded from versioned YAML (see
:mod:`training_pipeline.policy`) and serialized losslessly.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dfield, asdict
from typing import Any, Dict, List, Optional


def _F(*args, **kwargs):
    """Local alias for dataclasses.field to avoid name clashes with attribute `field`."""
    return dfield(*args, **kwargs)


@dataclass
class FieldSpec:
    name: str
    dtype: str = "any"            # "int","float","str","bool","any", or a custom tag
    role: str = "feature"         # "feature" | "label" | "group" | "metadata" | "id"
    required: bool = True
    nullable: bool = False
    pii: bool = False             # marks a sensitive/non-feature column
    secret: bool = False          # marks a column that must never contain real secrets
    allowed_values: Optional[List[Any]] = None
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LabelTaxonomy:
    """Allowed labels and the quality tiers they may come from.

    A label ``source`` is one of ``"human"`` (gold), ``"llm"`` (silver, with a
    required confidence), or ``"heuristic"`` (bronze). The taxonomy records which sources
    are permitted for the dataset overall, plus an optional confidence floor per source.
    """

    field: str = "label"
    classes: List[str] = _F(default_factory=list)
    allowed_sources: List[str] = _F(default_factory=lambda: ["human", "llm", "heuristic"])
    min_confidence_by_source: Dict[str, float] = _F(default_factory=dict)
    multilabel: bool = False
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LineageEntry:
    source_type: str = "manual"   # "manual","api","db","features","derivation"
    source_ref: str = ""          # uri/git sha / table name
    version: str = ""
    description: str = ""
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SplitConstraints:
    group_by: Optional[str] = None
    stratify: Optional[str] = None
    no_overlap: List[str] = _F(default_factory=list)  # columns whose values must not cross splits
    ratios: Dict[str, float] = _F(default_factory=lambda: {"train": 0.7, "validation": 0.15, "test": 0.15})
    seed: int = 0
    min_classes_per_split: int = 1   # every split must contain every class at least this many times

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QualitySpec:
    """Quality / provenance configuration attached to a contract.

    When ``require_provenance`` is true, every row must carry the provenance columns
    named in ``provenance_fields``. PII/secret scanning is configured via the
    ``pii_columns``/``secret_columns`` allow-lists and ``pii_patterns`` regex map.
    """

    require_provenance: bool = True
    provenance_fields: List[str] = _F(
        default_factory=lambda: ["source", "confidence", "reviewer", "timestamp", "rationale"]
    )
    max_missing_fraction: float = 0.05     # per-column missingness cap
    max_duplicate_fraction: float = 0.01   # duplicated-row fraction cap
    min_class_balance_ratio: float = 0.05  # min(minority/majority) by count
    label_conflict_allowed: bool = False    # may the same grouping key get >1 label?
    pii_columns: List[str] = _F(default_factory=list)
    secret_columns: List[str] = _F(default_factory=list)
    pii_patterns: Dict[str, str] = _F(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetContract:
    """The canonical, serializable dataset contract."""

    schema: List[FieldSpec] = _F(default_factory=list)
    label_taxonomy: LabelTaxonomy = _F(default_factory=LabelTaxonomy)
    quality: QualitySpec = _F(default_factory=QualitySpec)
    split: SplitConstraints = _F(default_factory=SplitConstraints)
    lineage: List[LineageEntry] = _F(default_factory=list)
    features: List[str] = _F(default_factory=list)  # declared feature columns for training
    name: str = ""
    version: str = "1"
    description: str = ""

    # --- accessors --------------------------------------------------------
    @property
    def fields_by_name(self) -> Dict[str, FieldSpec]:
        return {f.name: f for f in self.schema}

    @property
    def label_field(self) -> str:
        return self.label_taxonomy.field

    @property
    def feature_fields(self) -> List[str]:
        return self.features if self.features else [
            f.name for f in self.schema if f.role == "feature"
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "schema": [f.to_dict() for f in self.schema],
            "label_taxonomy": self.label_taxonomy.to_dict(),
            "quality": self.quality.to_dict(),
            "split": self.split.to_dict(),
            "lineage": [e.to_dict() for e in self.lineage],
            "features": self.features,
        }
