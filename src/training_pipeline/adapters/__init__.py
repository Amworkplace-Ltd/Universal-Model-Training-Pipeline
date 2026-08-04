"""Pluggable adapter interfaces for the training pipeline.

A *pipeline* run goes through a fixed sequence of stages:

    load -> validate -> feature_check -> split -> leakage_probe
         -> candidates (train + evaluate per seed) -> gate_check

Each stage is backed by an adapter that implements a small protocol. New modalities
(vision, text, RAG, agents) add new adapters that conform to these protocols; the
pipeline code itself does not change. The baseline tabular/JSONL adapters live in
:mod:`training_pipeline.adapters.tabular`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from ..artifacts import StageResult


class AdapterProtocol(Protocol):
    """Marker protocol for all adapters (carries a ``name`` and modality tag)."""

    name: str
    modality: str

    def config(self) -> Dict[str, Any]: ...


@runtime_checkable
class IngestionAdapter(AdapterProtocol, Protocol):
    """Loads raw data into the in-memory dataset representation."""

    def load(self, uri: str, **opts: Any) -> Dict[str, Any]: ...  # -> {"rows": [...], "meta": {...}}


@runtime_checkable
class SplitAdapter(AdapterProtocol, Protocol):
    """Produces group-aware, stratified, reproducible splits."""

    def split(self, data: Dict[str, Any], **opts: Any) -> Dict[str, Any]: ...  # -> {"splits": {...}}


@runtime_checkable
class TrainingAdapter(AdapterProtocol, Protocol):
    """Trains a candidate model from a split + feature spec (deterministic given seed)."""

    def train(self, splits: Dict[str, Any], features: List[str], seed: int, **opts: Any) -> Dict[str, Any]: ...


@runtime_checkable
class EvaluationAdapter(AdapterProtocol, Protocol):
    """Evaluates a trained candidate; returns metrics + FP/FN outcomes + calibration."""

    def evaluate(self, model: Dict[str, Any], splits: Dict[str, Any], seed: int, **opts: Any) -> Dict[str, Any]: ...


@runtime_checkable
class GateAdapter(AdapterProtocol, Protocol):
    """Non-bypassable promotion gate evaluation."""

    def gate_check(
        self,
        evaluation: Dict[str, Any],
        contract: Any,
        policy: Any,
        quality_artifact: Optional[Dict[str, Any]] = None,
        **opts: Any,
    ) -> StageResult: ...


_REGISTRY: Dict[str, Dict[str, type]] = {
    "ingestion": {},
    "split": {},
    "training": {},
    "evaluation": {},
    "gate": {},
}


def register_adapter(stage: str, name: str, cls: type) -> None:
    stage = stage.lower()
    if stage not in _REGISTRY:
        raise ValueError(f"unknown adapter stage: {stage!r}")
    _REGISTRY[stage][name.lower()] = cls


def get_adapter(stage: str, name: str) -> Any:
    stage = stage.lower()
    name = name.lower()
    if stage not in _REGISTRY or name not in _REGISTRY[stage]:
        raise KeyError(f"no {stage!r} adapter named {name!r}; registered: {list(_REGISTRY[stage])}")
    return _REGISTRY[stage][name]()


def registered(stage: str) -> List[str]:
    return sorted(_REGISTRY.get(stage.lower(), {}))
