"""Command-line interface.

Every command emits a single JSON artifact to stdout (and optionally a file). The CLI
is deliberately thin: it loads policies/contracts from versioned YAML, dispatches to the
orchestrator or a single stage, and writes the JSON envelope.

Commands:
    validate        -> contract validation artifact
    split           -> group-aware split artifact (overlap assertions)
    feature-check   -> feature compatibility artifact
    leakage-probe   -> cheap baseline leakage probe artifact
    candidates      -> seeded candidate execution/evaluation artifact
    cards           -> dataset + model cards
    gate-check      -> promotion gate decision artifact
    run             -> full pipeline (emits all artifacts + cards + promotion)
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from .artifacts import Artifact, ok, fail
from .contracts import DatasetContract
from .policy import DatasetPolicy, PromotionPolicy
from .adapters import get_adapter
from .adapters.validation import validate_dataset
from .adapters.splitting import generate_split
from .adapters.tabular import (
    leakage_probe, check_feature_compatibility, execute_candidates,
)
from .promotion import gate_check
from .cards import dataset_card, model_card
from .pipeline import Pipeline


def _load_dataset_policy(path: str) -> DatasetPolicy:
    return DatasetPolicy.from_file(path)


def _load_promotion_policy(path: str) -> PromotionPolicy:
    return PromotionPolicy.from_file(path)


def _parse_seeds(s: Optional[str]) -> List[int]:
    if not s:
        return []
    if "-" in s:
        lo, hi = s.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in s.split(",") if x.strip() != ""]


def _emit(obj: Any, out: Optional[str]) -> int:
    text = json.dumps(obj, indent=2, sort_keys=True, default=str)
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {out}")
    else:
        print(text)
    return 0


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_validate(args) -> int:
    contract = _load_dataset_policy(args.contract).to_contract()
    ingester = get_adapter("ingestion", args.ingestion)
    data = ingester.load(args.data)
    res = validate_dataset(data, contract, skip_pii_scan=args.skip_pii_scan)
    return _emit(Artifact(stage="validate", version=1, result=res, meta={"data": args.data}).to_dict(), args.out)


def cmd_split(args) -> int:
    policy = _load_dataset_policy(args.contract)
    contract = policy.to_contract()
    if args.seed is not None:
        contract.split.seed = args.seed
    ingester = get_adapter("ingestion", args.ingestion)
    data = ingester.load(args.data)
    artifact, res = generate_split(data, contract, seed=args.seed or contract.split.seed)
    envelope = Artifact(
        stage="split", version=1, result=res,
        meta={"sizes": {k: len(v) for k, v in artifact["splits"].items()}},
    )
    return _emit(envelope.to_dict(), args.out)


def cmd_feature_check(args) -> int:
    contract = _load_dataset_policy(args.contract).to_contract()
    candidate = args.features.split(",") if args.features else contract.feature_fields
    candidate = [c.strip() for c in candidate if c.strip()]
    res = check_feature_compatibility(contract, candidate)
    return _emit(Artifact(stage="feature_check", version=1, result=res).to_dict(), args.out)


def cmd_leakage_probe(args) -> int:
    contract = _load_dataset_policy(args.contract).to_contract()
    ingester = get_adapter("ingestion", args.ingestion)
    data = ingester.load(args.data)
    features = args.features.split(",") if args.features else contract.feature_fields
    features = [f.strip() for f in features if f.strip()]
    res = leakage_probe(data, contract, features=features, seed=args.seed, n_estimators=args.n_estimators)
    return _emit(Artifact(stage="leakage_probe", version=1, result=res).to_dict(), args.out)


def cmd_candidates(args) -> int:
    policy = _load_dataset_policy(args.contract)
    contract = policy.to_contract()
    ingester = get_adapter("ingestion", args.ingestion)
    data = ingester.load(args.data)
    features = args.features.split(",") if args.features else contract.feature_fields
    features = [f.strip() for f in features if f.strip()]
    split, _ = generate_split(data, contract, seed=args.seed)

    seeds = _parse_seeds(args.seeds) or [args.seed]
    trainer = get_adapter("training", args.training)
    evaluator = get_adapter("evaluation", args.evaluation)
    seed_result = execute_candidates(split, contract, features, trainer, evaluator, seeds, data=data)
    res = ok("candidates run", checks=seed_result)
    return _emit(Artifact(stage="candidates", version=1, result=res).to_dict(), args.out)


def cmd_cards(args) -> int:
    policy = _load_dataset_policy(args.contract)
    contract = policy.to_contract()
    ingester = get_adapter("ingestion", args.ingestion)
    data = ingester.load(args.data)
    vres = validate_dataset(data, contract)
    split_artifact, sres = generate_split(data, contract, seed=args.seed)
    lp = leakage_probe(data, contract, features=contract.feature_fields, seed=args.seed) if not args.skip_leakage else ok("skipped", checks={})
    seeds = _parse_seeds(args.seeds) or [args.seed]
    trainer = get_adapter("training", args.training)
    evaluator = get_adapter("evaluation", args.evaluation)
    seed_result = execute_candidates(split_artifact, contract, contract.feature_fields, trainer, evaluator, seeds, data=data)
    chosen = sorted(seed_result["per_seed"], key=lambda p: p["evaluation"]["metrics"]["accuracy"])
    primary_eval = chosen[len(chosen) // 2]["evaluation"]

    promotion_policy = _load_promotion_policy(args.promotion_policy) if args.promotion_policy else PromotionPolicy()
    gres = gate_check(primary_eval, contract, promotion_policy, quality_artifact={"result": vres.to_dict()}, seed_result=seed_result)

    package = {
        "dataset_card": dataset_card(
            contract,
            quality_artifact=vres.to_dict(),
            split_artifact={"checks": sres.checks},
            leakage_artifact=lp.to_dict() if isinstance(lp, StageResult) else None,
        ),
        "model_card": model_card(contract, primary_eval, seed_result, {"result": gres.to_dict()}),
    }
    return _emit(package, args.out)


def cmd_gate_check(args) -> int:
    contract = _load_dataset_policy(args.contract).to_contract()
    promotion_policy = _load_promotion_policy(args.promotion_policy)
    with open(args.evaluation, "r", encoding="utf-8") as fh:
        evaluation = json.load(fh)
    seed_result = None
    if args.seed_result:
        with open(args.seed_result, "r", encoding="utf-8") as fh:
            seed_result = json.load(fh)
    res = gate_check(
        evaluation, contract, promotion_policy,
        seed_result=seed_result,
        latency_p99_ms=args.latency_p99_ms,
        memory_mb=args.memory_mb,
        cost_per_1k=args.cost_per_1k,
    )
    rc = _emit(Artifact(stage="gate_check", version=1, result=res).to_dict(), args.out)
    if args.fail_on_refuse and not res.passed:
        return 1
    return rc


def cmd_run(args) -> int:
    contract = _load_dataset_policy(args.contract).to_contract()
    promotion_policy = _load_promotion_policy(args.promotion_policy)
    seeds = _parse_seeds(args.seeds)
    pipeline = Pipeline(ingestion=args.ingestion, split=args.split, training=args.training, evaluation=args.evaluation)
    package = pipeline.run(
        args.data, contract, promotion_policy,
        seed=args.seed,
        seeds=seeds or None,
        latency_p99_ms=args.latency_p99_ms,
        memory_mb=args.memory_mb,
        cost_per_1k=args.cost_per_1k,
        skip_leakage_probe=args.skip_leakage,
    )
    rc = _emit(package, args.out)
    if args.fail_on_refuse and not package["promoted"]:
        return 1
    return rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="training-pipeline", description="ML training quality / promotion control plane")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--contract", required=True, help="dataset contract YAML path")
        sp.add_argument("--out", default=None, help="write JSON artifact to this path instead of stdout")

    sp = sub.add_parser("validate", help="contract validation artifact")
    common(sp)
    sp.add_argument("--data", required=True)
    sp.add_argument("--ingestion", default="tabular_jsonl")
    sp.add_argument("--skip-pii-scan", action="store_true")
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("split", help="group-aware split artifact")
    common(sp)
    sp.add_argument("--data", required=True)
    sp.add_argument("--ingestion", default="tabular_jsonl")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_split)

    sp = sub.add_parser("feature-check", help="feature compatibility artifact")
    common(sp)
    sp.add_argument("--features", default=None, help="comma-separated candidate features")
    sp.set_defaults(func=cmd_feature_check)

    sp = sub.add_parser("leakage-probe", help="cheap baseline leakage probe artifact")
    common(sp)
    sp.add_argument("--data", required=True)
    sp.add_argument("--ingestion", default="tabular_jsonl")
    sp.add_argument("--features", default=None)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--n-estimators", type=int, default=50)
    sp.set_defaults(func=cmd_leakage_probe)

    sp = sub.add_parser("candidates", help="seeded candidate execution/evaluation artifact")
    common(sp)
    sp.add_argument("--data", required=True)
    sp.add_argument("--ingestion", default="tabular_jsonl")
    sp.add_argument("--training", default="logistic_baseline")
    sp.add_argument("--evaluation", default="evaluator")
    sp.add_argument("--features", default=None)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--seeds", default=None, help="e.g. '1,2,3' or '1-5'")
    sp.set_defaults(func=cmd_candidates)

    sp = sub.add_parser("cards", help="dataset + model cards")
    common(sp)
    sp.add_argument("--data", required=True)
    sp.add_argument("--ingestion", default="tabular_jsonl")
    sp.add_argument("--training", default="logistic_baseline")
    sp.add_argument("--evaluation", default="evaluator")
    sp.add_argument("--promotion-policy", default=None)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--seeds", default=None)
    sp.add_argument("--skip-leakage", action="store_true")
    sp.set_defaults(func=cmd_cards)

    sp = sub.add_parser("gate-check", help="promotion gate decision artifact")
    common(sp)
    sp.add_argument("--evaluation", required=True, help="evaluation JSON path")
    sp.add_argument("--promotion-policy", required=True)
    sp.add_argument("--seed-result", default=None)
    sp.add_argument("--latency-p99-ms", type=float, default=None)
    sp.add_argument("--memory-mb", type=float, default=None)
    sp.add_argument("--cost-per-1k", type=float, default=None)
    sp.add_argument("--fail-on-refuse", action="store_true",
                    help="exit non-zero when the gate refuses (CI-friendly)")
    sp.set_defaults(func=cmd_gate_check)

    sp = sub.add_parser("run", help="full pipeline")
    common(sp)
    sp.add_argument("--data", required=True)
    sp.add_argument("--promotion-policy", required=True)
    sp.add_argument("--ingestion", default="tabular_jsonl")
    sp.add_argument("--split", default="group_aware")
    sp.add_argument("--training", default="logistic_baseline")
    sp.add_argument("--evaluation", default="evaluator")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--seeds", default=None)
    sp.add_argument("--latency-p99-ms", type=float, default=None)
    sp.add_argument("--memory-mb", type=float, default=None)
    sp.add_argument("--cost-per-1k", type=float, default=None)
    sp.add_argument("--skip-leakage", action="store_true")
    sp.add_argument("--fail-on-refuse", action="store_true",
                    help="exit non-zero when promotion is refused (CI-friendly)")
    sp.set_defaults(func=cmd_run)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


# re-export for type-checking in cards cmd
from .artifacts import StageResult  # noqa: E402


if __name__ == "__main__":
    sys.exit(main())
