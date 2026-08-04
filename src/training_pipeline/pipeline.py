"""Pipeline orchestrator.

Stitches the adapters together in the fixed sequence
``load -> validate -> feature_check -> split -> leakage_probe -> candidates (train +
evaluate per seed) -> gate_check`` and emits JSON artifacts for each stage. The
orchestrator does *not* know about any specific modality: it talks to adapters via the
registry.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .adapters import get_adapter, registered
from .adapters.tabular import (
    TabularJSONLIngestion,
    LogisticBaselineTrainer,
    HoldingEvaluationAdapter,
    leakage_probe,
    check_feature_compatibility,
    execute_candidates,
)
from .contracts import DatasetContract
from .policy import PromotionPolicy
from .promotion import gate_check
from .cards import dataset_card, model_card
from .artifacts import Artifact, StageResult, ok, fail


class Pipeline:
    def __init__(
        self,
        *,
        ingestion: str = "tabular_jsonl",
        split: str = "group_aware",
        training: str = "logistic_baseline",
        evaluation: str = "evaluator",
    ):
        self.ingestion_name = ingestion
        self.split_name = split
        self.training_name = training
        self.evaluation_name = evaluation

    def run(
        self,
        uri: str,
        contract: DatasetContract,
        promotion_policy: PromotionPolicy,
        *,
        seed: int = 0,
        seeds: Optional[List[int]] = None,
        latency_p99_ms: Optional[float] = None,
        memory_mb: Optional[float] = None,
        cost_per_1k: Optional[float] = None,
        feature_check: Optional[List[str]] = None,
        skip_leakage_probe: bool = False,
    ) -> Dict[str, Any]:
        artifacts: Dict[str, Artifact] = {}

        # 1. load
        ingester = get_adapter("ingestion", self.ingestion_name)
        data = ingester.load(uri)
        artifacts["load"] = Artifact(
            stage="load", version=1, result=ok("loaded", checks={"uri": uri, "n": len(data.get("rows", []))})
        )

        # 2. validate
        from .adapters.validation import validate_dataset
        vres = validate_dataset(data, contract)
        artifacts["validate"] = Artifact(stage="validate", version=1, result=vres)
        if not vres.passed:
            artifacts["split"] = Artifact(stage="split", version=1, result=fail("split.skipped", "validation failed; cannot split"))
            artifacts["gate_check"] = Artifact(
                stage="gate_check", version=1,
                result=fail("promotion.failed", "dataset contract validation failed; promotion refused"),
            )
            return self._package(contract, artifacts, None, None, None, promotion_policy)

        # 3. feature compatibility (declared or candidate)
        feat_check_list = feature_check or contract.feature_fields
        fc = check_feature_compatibility(contract, feat_check_list)
        artifacts["feature_check"] = Artifact(stage="feature_check", version=1, result=fc)
        if not fc.passed:
            artifacts["split"] = Artifact(stage="split", version=1, result=fail("split.skipped", "feature check failed"))
            artifacts["gate_check"] = Artifact(
                stage="gate_check", version=1,
                result=fail("promotion.failed", "feature compatibility failed; promotion refused"),
            )
            return self._package(contract, artifacts, None, None, None, promotion_policy)

        # 4. split
        from .adapters.splitting import generate_split
        split_artifact, sres = generate_split(data, contract, seed=seed)
        artifacts["split"] = Artifact(stage="split", version=1, result=sres)
        if not sres.passed:
            artifacts["gate_check"] = Artifact(
                stage="gate_check", version=1,
                result=fail("promotion.failed", "split overlap assertions failed; promotion refused"),
            )
            return self._package(contract, artifacts, split_artifact, None, None, promotion_policy)

        # 5. leakage probe (cheap baseline)
        if not skip_leakage_probe:
            lp = leakage_probe(data, contract, features=feat_check_list, seed=seed)
            artifacts["leakage_probe"] = Artifact(stage="leakage_probe", version=1, result=lp)
        else:
            artifacts["leakage_probe"] = Artifact(
                stage="leakage_probe", version=1, result=ok("leakage_probe.skipped", checks={"reason": "skipped"})
            )

        # 6. seeded candidate execution/evaluation
        seeds = seeds or [seed]
        trainer = get_adapter("training", self.training_name)
        evaluator = get_adapter("evaluation", self.evaluation_name)
        seed_result = execute_candidates(split_artifact, contract, feat_check_list, trainer, evaluator, seeds, data=data)
        artifacts["candidates"] = Artifact(
            stage="candidates", version=1,
            result=ok("candidates run", checks=seed_result),
        )

        # use the last (or primary) seed evaluation for promotion
        primary_eval = seed_result["per_seed"][0]["evaluation"]
        # spread seeds -> pick evaluation with median accuracy
        chosen = sorted(seed_result["per_seed"], key=lambda p: p["evaluation"]["metrics"]["accuracy"])
        primary_eval = chosen[len(chosen) // 2]["evaluation"]

        # 7. promotion gate
        gres = gate_check(
            primary_eval, contract, promotion_policy,
            quality_artifact=artifacts["validate"].to_dict(),
            seed_result=seed_result,
            latency_p99_ms=latency_p99_ms,
            memory_mb=memory_mb,
            cost_per_1k=cost_per_1k,
        )
        artifacts["gate_check"] = Artifact(stage="gate_check", version=1, result=gres)

        return self._package(contract, artifacts, split_artifact, primary_eval, seed_result, promotion_policy)

    @staticmethod
    def _package(
        contract: DatasetContract,
        artifacts: Dict[str, Artifact],
        split_artifact,
        evaluation,
        seed_result,
        promotion_policy: PromotionPolicy,
    ) -> Dict[str, Any]:
        q = artifacts.get("validate").to_dict() if artifacts.get("validate") else None
        s = artifacts.get("split").to_dict() if artifacts.get("split") else None
        lp = artifacts.get("leakage_probe").to_dict() if artifacts.get("leakage_probe") else None
        gc = artifacts.get("gate_check").to_dict() if artifacts.get("gate_check") else None
        return {
            "contract": contract.to_dict(),
            "promotion_policy": promotion_policy.to_dict(),
            "artifacts": {k: v.to_dict() for k, v in artifacts.items()},
            "dataset_card": dataset_card(contract, q, s, lp),
            "model_card": (model_card(contract, evaluation, seed_result, gc) if evaluation else None),
            "promoted": bool(gc and gc["result"]["status"] == "ok"),
        }
