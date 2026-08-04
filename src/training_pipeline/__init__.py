"""Minimal no-UI control-plane MVP for an ML training quality / evaluation / promotion pipeline.

The package is structured around a small set of pluggable interfaces so that new
modalities (vision, text, RAG, agents) can be added without changing the pipeline:

    load -> validate -> split -> train -> evaluate -> gate_check

Every stage emits a JSON artifact (see :mod:`training_pipeline.artifacts`). Promotion
is *non-bypassable*: a candidate cannot be registered unless the configured gates pass.
Frontier-model integration, where present, is restricted to an optional review-queue
*proposal* mechanism and is never used for final labeling or self-certifying evaluation.
"""

from .artifacts import Artifact, StageResult, ok, fail
from .contracts import DatasetContract, LabelTaxonomy, LineageEntry
from .policy import DatasetPolicy, PromotionPolicy, GateSpec
from .adapters import (
    AdapterProtocol,
    IngestionAdapter,
    SplitAdapter,
    TrainingAdapter,
    EvaluationAdapter,
    register_adapter,
    get_adapter,
)
from .pipeline import Pipeline

__all__ = [
    "Artifact",
    "StageResult",
    "ok",
    "fail",
    "DatasetContract",
    "LabelTaxonomy",
    "LineageEntry",
    "DatasetPolicy",
    "PromotionPolicy",
    "GateSpec",
    "AdapterProtocol",
    "IngestionAdapter",
    "SplitAdapter",
    "TrainingAdapter",
    "EvaluationAdapter",
    "register_adapter",
    "get_adapter",
    "Pipeline",
]

__version__ = "0.1.0"
