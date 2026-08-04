"""Versioned YAML policies: dataset policy + non-bypassable promotion policy.

Both policies are plain dataclasses loadable from / dumpable to YAML. The
:class:`PromotionPolicy` enumerates the gates that *must* pass before a candidate can
be registered. There is intentionally no escape hatch in the policy format: a gate that
is listed is enforced by :func:`gate_check`, and a gate that is omitted is simply not
evaluated. There is no ``"override"`` field and no way for a candidate (frontier model or
otherwise) to self-certify.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

import yaml

from .contracts import (
    DatasetContract,
    FieldSpec,
    LabelTaxonomy,
    LineageEntry,
    QualitySpec,
    SplitConstraints,
)


CONTRACT_VERSION = 1
POLICY_VERSION = 1


# --------------------------------------------------------------------------- #
# Dataset policy: the versioned YAML that produces a DatasetContract.
# --------------------------------------------------------------------------- #
@dataclass
class DatasetPolicy:
    """A versioned YAML description that materializes into a :class:`DatasetContract`."""

    name: str = ""
    version: str = "1"
    description: str = ""
    schema: List[Dict[str, Any]] = field(default_factory=list)
    label_taxonomy: Dict[str, Any] = field(default_factory=dict)
    quality: Dict[str, Any] = field(default_factory=dict)
    split: Dict[str, Any] = field(default_factory=dict)
    lineage: List[Dict[str, Any]] = field(default_factory=list)
    features: List[str] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, text: str) -> "DatasetPolicy":
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise ValueError("dataset policy YAML must be a mapping")
        return cls(
            name=data.get("name", ""),
            version=str(data.get("version", "1")),
            description=data.get("description", ""),
            schema=list(data.get("schema", []) or []),
            label_taxonomy=dict(data.get("label_taxonomy", {}) or {}),
            quality=dict(data.get("quality", {}) or {}),
            split=dict(data.get("split", {}) or {}),
            lineage=list(data.get("lineage", []) or []),
            features=list(data.get("features", []) or []),
        )

    @classmethod
    def from_file(cls, path: str) -> "DatasetPolicy":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_yaml(fh.read())

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_contract(self) -> DatasetContract:
        return materialize_contract(self)


def materialize_contract(policy: DatasetPolicy) -> DatasetContract:
    """Turn a dataset policy into a validated :class:`DatasetContract`."""
    schema = [FieldSpec(**s) for s in policy.schema]
    lt = LabelTaxonomy(**(policy.label_taxonomy or {}))
    quality = QualitySpec(**(policy.quality or {}))
    split = SplitConstraints(**(policy.split or {}))
    lineage = [LineageEntry(**e) for e in (policy.lineage or [])]
    return DatasetContract(
        name=policy.name,
        version=policy.version,
        description=policy.description,
        schema=schema,
        label_taxonomy=lt,
        quality=quality,
        split=split,
        lineage=lineage,
        features=list(policy.features or []),
    )


# --------------------------------------------------------------------------- #
# Promotion policy
# --------------------------------------------------------------------------- #
@dataclass
class GateSpec:
    """A single promotion gate.

    ``metric`` is the path into the evaluation artifact (e.g. ``metrics.accuracy`` or
    ``outcome.fp``). ``op`` is one of ``>= <= == > < !=``; ``threshold`` is the required
    value. ``required`` controls whether the gate *must* be present in the evaluation
    artifact (True) or is advisory (False). There is no ``"skip"`` field.
    """

    name: str
    metric: str
    op: str = ">="
    threshold: Any = 0.0
    required: bool = True
    description: str = ""

    def evaluate(self, value: Any) -> bool:
        ops = {
            ">=": lambda a, b: a is not None and a >= b,
            "<=": lambda a, b: a is not None and a <= b,
            "==": lambda a, b: a == b,
            ">": lambda a, b: a is not None and a > b,
            "<": lambda a, b: a is not None and a < b,
            "!=": lambda a, b: a != b,
        }
        if self.op not in ops:
            return False
        try:
            return bool(ops[self.op](value, self.threshold))
        except TypeError:
            return False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PromotionPolicy:
    """The non-bypassable promotion policy.

    ``gates`` are evaluated against the evaluation artifact. ``required_lineage`` names
    lineage entries that must be present on the dataset contract (e.g.
    ``["source", "reviewer"]``).
    """

    gates: List[GateSpec] = field(default_factory=list)
    required_lineage: List[str] = field(default_factory=list)
    calibration_required: bool = False
    calibration_gap_max: Optional[float] = None     # max allowed |confidence - accuracy| bin gap
    seed_uncertainty_max: Optional[float] = None    # max allowed std of a metric across seeds
    latency_p99_max_ms: Optional[float] = None
    memory_max_mb: Optional[float] = None
    cost_per_1k_max: Optional[float] = None
    description: str = ""

    @classmethod
    def from_yaml(cls, text: str) -> "PromotionPolicy":
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise ValueError("promotion policy YAML must be a mapping")
        gates = [GateSpec(**g) for g in (data.get("gates") or [])]
        kw = {k: v for k, v in data.items() if k != "gates"}
        return cls(gates=gates, **kw)

    @classmethod
    def from_file(cls, path: str) -> "PromotionPolicy":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_yaml(fh.read())

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["gates"] = [g.to_dict() for g in self.gates]
        return d

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)
