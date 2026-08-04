"""Non-bypassable promotion gate check.

The promotion gate is the *only* mechanism that can mark a candidate as promotable.
It evaluates every gate in the :class:`PromotionPolicy` against the evaluation artifact
produced by a candidate run. Critical invariants:

* There is no per-gate ``"skip"``/``"override"`` field and never will be.
* A gate whose ``metric`` is missing from the evaluation and is ``required`` -> FAIL.
* Required lineage fields missing from the contract -> FAIL.
* Calibration/seed-uncertainty/latency/memory/cost thresholds are all evaluated as hard
  gates when configured.
* A frontier-model "review" *proposal* can be attached as advisory metadata only; it can
  never satisfy a gate on its own.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .artifacts import StageResult, ok, fail
from .contracts import DatasetContract
from .policy import PromotionPolicy


def _get_path(d: Any, dotted: str) -> Any:
    cur: Any = d
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit():
            try:
                cur = cur[int(part)]
            except (IndexError, ValueError):
                return None
        else:
            return None
    return cur


def gate_check(
    evaluation: Dict[str, Any],
    contract: DatasetContract,
    policy: PromotionPolicy,
    quality_artifact: Optional[Dict[str, Any]] = None,
    *,
    lineage_values: Optional[Dict[str, str]] = None,
    latency_p99_ms: Optional[float] = None,
    memory_mb: Optional[float] = None,
    cost_per_1k: Optional[float] = None,
    seed_result: Optional[Dict[str, Any]] = None,
    frontier_proposal: Optional[Dict[str, Any]] = None,
) -> StageResult:
    """Evaluate the promotion policy against a candidate evaluation artifact.

    Returns a failing StageResult (code ``promotion.failed``) if *any* required gate
    fails; otherwise an ok result. The list of evaluated gates is recorded in ``checks``.
    """
    violations: List[Dict[str, Any]] = []
    evaluated: List[Dict[str, Any]] = []

    # --- required lineage ----------------------------------------------- #
    lineage_map = {e.source_type: e.source_ref for e in contract.lineage}
    if lineage_values:
        lineage_map.update(lineage_values)
    for req in policy.required_lineage:
        if not lineage_map.get(req):
            violations.append({
                "check": "promotion.lineage.missing",
                "required": req,
                "message": f"required lineage field {req!r} not present",
            })

    # --- configured gates ----------------------------------------------- #
    for gate in policy.gates:
        # resolve metric path: first against evaluation, then seed_result, then quality
        value = _get_path(evaluation, gate.metric)
        if value is None and seed_result is not None:
            value = _get_path(seed_result, gate.metric)
        if value is None and quality_artifact is not None:
            value = _get_path(quality_artifact, gate.metric)
        evaluated.append({
            "name": gate.name,
            "metric": gate.metric,
            "value": value,
            "op": gate.op,
            "threshold": gate.threshold,
            "required": gate.required,
            "result": None,
        })
        if value is None:
            if gate.required:
                violations.append({
                    "check": "promotion.gate.missing_metric",
                    "gate": gate.name,
                    "metric": gate.metric,
                })
                evaluated[-1]["result"] = "missing-required-fail"
            else:
                evaluated[-1]["result"] = "missing-advisory"
            continue
        passed = gate.evaluate(value)
        evaluated[-1]["result"] = "pass" if passed else "fail"
        if not passed:
            violations.append({
                "check": "promotion.gate.failed",
                "gate": gate.name,
                "metric": gate.metric,
                "value": value,
                "op": gate.op,
                "threshold": gate.threshold,
            })

    # --- calibration / seed uncertainty --------------------------------- #
    if policy.calibration_required or policy.calibration_gap_max is not None:
        cal = evaluation.get("calibration", {})
        gap = cal.get("max_abs_conf_accuracy_gap")
        if gap is None:
            violations.append({"check": "promotion.calibration.missing", "message": "calibration gap absent but required"})
        else:
            entry: Dict[str, Any] = {"name": "calibration.gap", "value": gap, "result": "ok"}
            if policy.calibration_gap_max is not None:
                ok_flag = gap <= policy.calibration_gap_max
                entry["threshold"] = policy.calibration_gap_max
                entry["result"] = "ok" if ok_flag else "fail"
                if not ok_flag:
                    violations.append({
                        "check": "promotion.calibration.gap_exceeded",
                        "value": gap,
                        "threshold": policy.calibration_gap_max,
                    })
            evaluated.append(entry)
    if policy.seed_uncertainty_max is not None and seed_result is not None:
        std = seed_result.get("seed_uncertainty", {}).get("accuracy_std")
        if std is None:
            violations.append({"check": "promotion.seed_uncertainty.missing"})
        else:
            ok_flag = std <= policy.seed_uncertainty_max
            evaluated.append({"name": "seed_uncertainty", "value": std, "threshold": policy.seed_uncertainty_max, "result": "ok" if ok_flag else "fail"})
            if not ok_flag:
                violations.append({"check": "promotion.seed_uncertainty.exceeded", "value": std, "threshold": policy.seed_uncertainty_max})

    # --- latency / memory / cost hard gates ----------------------------- #
    if policy.latency_p99_max_ms is not None:
        ok_flag = latency_p99_ms is not None and latency_p99_ms <= policy.latency_p99_max_ms
        evaluated.append({"name": "latency.p99", "value": latency_p99_ms, "threshold": policy.latency_p99_max_ms, "result": "ok" if ok_flag else "fail"})
        if not ok_flag:
            violations.append({"check": "promotion.latency.exceeded", "value": latency_p99_ms, "threshold": policy.latency_p99_max_ms})
    if policy.memory_max_mb is not None:
        ok_flag = memory_mb is not None and memory_mb <= policy.memory_max_mb
        evaluated.append({"name": "memory", "value": memory_mb, "threshold": policy.memory_max_mb, "result": "ok" if ok_flag else "fail"})
        if not ok_flag:
            violations.append({"check": "promotion.memory.exceeded", "value": memory_mb, "threshold": policy.memory_max_mb})
    if policy.cost_per_1k_max is not None:
        ok_flag = cost_per_1k is not None and cost_per_1k <= policy.cost_per_1k_max
        evaluated.append({"name": "cost.per_1k", "value": cost_per_1k, "threshold": policy.cost_per_1k_max, "result": "ok" if ok_flag else "fail"})
        if not ok_flag:
            violations.append({"check": "promotion.cost.exceeded", "value": cost_per_1k, "threshold": policy.cost_per_1k_max})

    # --- coverage (every test class present) ---------------------------- #
    # note: minimal coverage gate: stratify column present in every split is checked at
    # split time; here we just require evaluation reports all contract classes.
    if contract.label_taxonomy.classes:
        ev_classes = set(evaluation.get("classes", []))
        missing_classes = set(contract.label_taxonomy.classes) - ev_classes
        if missing_classes:
            violations.append({"check": "promotion.coverage.classes_missing", "missing": sorted(missing_classes)})

    # --- frontier proposal is advisory only ------------------------------ #
    advisories: List[Dict[str, Any]] = []
    if frontier_proposal is not None:
        advisories.append({
            "type": "frontier_review_proposal",
            "advisory": True,
            "proposal": frontier_proposal,
            "note": "frontier model proposal is advisory only; it does not satisfy any gate",
        })

    checks: Dict[str, Any] = {
        "gates": evaluated,
        "lineage_present": {k: bool(v) for k, v in lineage_map.items()},
        "advisories": advisories,
    }

    if violations:
        return fail("promotion.failed", f"{len(violations)} gate violation(s)", checks=checks, violations=violations)
    return ok("promotion.cleared", checks=checks)
