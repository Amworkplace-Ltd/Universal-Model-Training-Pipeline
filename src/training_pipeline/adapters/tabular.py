"""Baseline tabular/JSONL adapter implementations.

These are the *reference* adapters. They use scikit-learn for a real (but cheap) model
so the pipeline is functional end-to-end, while keeping the interfaces modality-agnostic.
"""

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..contracts import DatasetContract
from ..artifacts import StageResult, ok, fail
from ..adapters import register_adapter
from . import validation as validation_mod
from . import splitting as splitting_mod


# =========================================================================== #
# Ingestion: JSONL loader
# =========================================================================== #
class TabularJSONLIngestion:
    name = "tabular_jsonl"
    modality = "tabular"

    def config(self) -> Dict[str, Any]:
        return {"modality": self.modality, "format": "jsonl"}

    def load(self, uri: str, **opts: Any) -> Dict[str, Any]:
        path = uri
        if not os.path.exists(path):
            # allow inline json string
            if uri.lstrip().startswith("["):
                rows = json.loads(uri)
            else:
                raise FileNotFoundError(f"no dataset at {uri}")
        else:
            rows = []
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        return {"rows": rows, "meta": {"uri": uri, "n": len(rows)}}


# =========================================================================== #
# Contract validation adapter (wraps the pure validation logic)
# =========================================================================== #
class ContractValidationAdapter:
    name = "default"
    modality = "tabular"

    def config(self) -> Dict[str, Any]:
        return {"modality": self.modality}

    def validate(self, data: Dict[str, Any], contract: DatasetContract, **opts: Any) -> StageResult:
        return validation_mod.validate_dataset(data, contract, **opts)


# =========================================================================== #
# Split adapters
# =========================================================================== #
class GroupAwareSplitAdapter:
    """Adapter wrapper around :func:`splitting_mod.generate_split`."""

    name = "group_aware"
    modality = "tabular"

    def config(self) -> Dict[str, Any]:
        return {"modality": self.modality}

    def split(self, data: Dict[str, Any], contract: DatasetContract, seed: int = 0, **opts: Any) -> Dict[str, Any]:
        artifact, _ = splitting_mod.generate_split(data, contract, seed=seed)
        return artifact


# =========================================================================== #
# Feature compatibility check
# =========================================================================== #
def check_feature_compatibility(
    contract: DatasetContract, candidate_features: List[str], present_columns: Optional[List[str]] = None
) -> StageResult:
    """Ensure candidate features exist in the contract and are not PII/secret."""
    spec = contract.fields_by_name
    violations: List[Dict[str, Any]] = []
    for feat in candidate_features:
        if feat not in spec:
            violations.append({"check": "feature.unknown", "feature": feat, "message": "not in contract schema"})
            continue
        fspec = spec[feat]
        if fspec.pii:
            violations.append({"check": "feature.pii", "feature": feat, "message": "PII field used as feature"})
        if fspec.secret:
            violations.append({"check": "feature.secret", "feature": feat, "message": "secret field used as feature"})
        if fspec.role in ("metadata", "group"):
            violations.append({"check": "feature.role", "feature": feat, "role": fspec.role})
    checks = {
        "candidate_features": candidate_features,
        "contract_features": contract.feature_fields,
        "n_requested": len(candidate_features),
    }
    if violations:
        return fail("feature.incompatible", f"{len(violations)} feature incompatibilities", checks=checks, violations=violations)
    return ok("features compatible", checks=checks)


# =========================================================================== #
# Training adapter: seeded LogisticRegression baseline
# =========================================================================== #
def _rows_to_frame(rows: List[Dict[str, Any]], features: List[str], label_field: str) -> "tuple[pd.DataFrame, pd.Series]":
    df = pd.DataFrame(rows)
    X = df[features].apply(pd.to_numeric, errors="coerce").fillna(0).astype(float)
    y = df[label_field].astype(str)
    return X, y


class LogisticBaselineTrainer:
    name = "logistic_baseline"
    modality = "tabular"

    def config(self) -> Dict[str, Any]:
        return {"modality": self.modality, "model": "LogisticRegression"}

    def train(
        self, splits: Dict[str, Any], features: List[str], seed: int = 0, label_field: str = "label", **opts: Any
    ) -> Dict[str, Any]:
        train_rows = splits["splits"].get("train", []) if "splits" in splits else splits.get("train", [])
        X, y = _rows_to_frame(train_rows, features, label_field)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        clf = LogisticRegression(max_iter=200, random_state=seed, class_weight="balanced")
        clf.fit(Xs, y)
        return {
            "model_obj": clf,
            "scaler": scaler,
            "features": list(features),
            "label_field": label_field,
            "classes": list(clf.classes_),
            "seed": seed,
            "n_train": int(len(train_rows)),
        }


# =========================================================================== #
# Cheap baseline leakage probes
# =========================================================================== #
def leakage_probe(
    data: Dict[str, Any],
    contract: DatasetContract,
    features: Optional[List[str]] = None,
    seed: int = 0,
    n_estimators: int = 50,
) -> StageResult:
    """Cheap random-forest feature-importance probe.

    Flags features whose importance is suspiciously concentrated (a single feature
    carrying most predictive signal is a classic shortcut / leak). This is a *probe*, not a
    gate: it produces a warning that the promotion gate can opt to turn into a hard fail.
    """
    try:
        from sklearn.ensemble import RandomForestClassifier
    except Exception:
        return ok("leakage_probe.skipped", checks={"reason": "sklearn unavailable"})

    rows = data.get("rows") if isinstance(data, dict) else []
    if not rows:
        return fail("leakage_probe.no_data", "no rows to probe")
    lf = contract.label_field
    if not any(lf in r for r in rows):
        return fail("leakage_probe.no_label", "no label field present")

    features = features or contract.feature_fields
    if not features:
        return ok("leakage_probe.skipped", checks={"reason": "no features declared"})

    labels_set = {str(r.get(lf)) for r in rows if lf in r}
    if len(labels_set) < 2:
        return ok("leakage_probe.skipped", checks={"reason": f"only {labels_set} labels present"})

    df = pd.DataFrame(rows)
    X = df[features].apply(pd.to_numeric, errors="coerce").fillna(0).astype(float)
    y = df[lf].astype(str)
    rf = RandomForestClassifier(n_estimators=max(5, min(n_estimators, 200)), random_state=seed, max_depth=5, n_jobs=1)
    rf.fit(X, y)
    importances = {feat: float(imp) for feat, imp in zip(features, rf.feature_importances_)}
    sorted_imp = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
    top_feat, top_val = sorted_imp[0]
    total = sum(importances.values()) or 1.0
    top_share = top_val / total
    checks = {
        "feature_importances": importances,
        "top_feature": top_feat,
        "top_share": round(top_share, 4),
        "all_features": features,
    }
    violations = []
    # crude shortcut heuristic: any single feature carrying >=80% share is suspicious
    if top_share >= 0.8:
        violations.append({
            "check": "leakage.shortcut_feature",
            "feature": top_feat,
            "top_share": round(top_share, 4),
            "threshold": 0.8,
            "message": f"feature {top_feat!r} carries {top_share:.2f} of importance (possible shortcut/leak)",
        })
    if violations:
        return fail("leakage.shortcut", "shortcut feature detected", checks=checks, violations=violations)
    return ok("leakage_probe.passed", checks=checks)


# =========================================================================== #
# Evaluation adapter: metrics + FP/FN outcome + calibration/seed uncertainty
# =========================================================================== #
def _to_numeric_matrix(rows, features, scaler=None):
    df = pd.DataFrame(rows)
    X = df[features].apply(pd.to_numeric, errors="coerce").fillna(0).astype(float)
    if scaler is not None:
        X = scaler.transform(X)
    return X


_POSITIVE_MARKERS = {"attack", "harmful", "unsafe", "malicious", "positive", "pos", "bad", "1", "true", "yes"}
_NEGATIVE_MARKERS = {"benign", "safe", "harmless", "ok", "clean", "negative", "neg", "0", "false", "no"}


def _resolve_outcome_labels(classes, pos_override=None):
    """Return ``(pos_label, neg_label)`` for FP/FN counting, or ``(None, None)`` when
    the class vocabulary cannot be resolved. An explicit ``pos_override`` wins when it
    names a known class. Ambiguity yields None so downstream required gates fail as
    missing rather than passing on a vacuous zero."""
    if pos_override is not None and pos_override in classes:
        others = [c for c in classes if c != pos_override]
        return pos_override, (others[0] if len(others) == 1 else None)
    if len(classes) != 2:
        return None, None
    a, b = classes
    a_pos, b_pos = str(a).lower() in _POSITIVE_MARKERS, str(b).lower() in _POSITIVE_MARKERS
    a_neg, b_neg = str(a).lower() in _NEGATIVE_MARKERS, str(b).lower() in _NEGATIVE_MARKERS
    if a_pos and not b_pos:
        return a, b
    if b_pos and not a_pos:
        return b, a
    if a_neg and not b_neg:
        return b, a
    if b_neg and not a_neg:
        return a, b
    return None, None


def evaluate_candidate(
    model: Dict[str, Any], splits: Dict[str, Any], seed: int = 0, **opts: Any
) -> Dict[str, Any]:
    """Evaluate a trained candidate on the held-out ``test`` split."""
    clf = model["model_obj"]
    scaler = model.get("scaler")
    features = model["features"]
    label_field = model["label_field"]
    classes = list(clf.classes_)

    split_map = splits.get("splits", splits)
    test_rows = split_map.get("test", [])
    val_rows = split_map.get("validation", [])
    if not test_rows and val_rows:
        test_rows = val_rows  # fall back so small datasets still evaluate

    X = _to_numeric_matrix(test_rows, features, scaler)
    y_true = [str(r.get(label_field)) for r in test_rows]
    if not y_true:
        return {"metrics": {}, "outcome": {}, "n_test": 0, "seed": seed}
    y_pred = clf.predict(X)
    try:
        y_proba = clf.predict_proba(X)
        proba_dict = {c: y_proba[:, j].tolist() for j, c in enumerate(classes)}
    except (NotFittedError, AttributeError):
        proba_dict = {}

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # FP/FN outcome: resolve which class is the semantic "positive" (harm/attack)
    # class. If the vocabulary cannot be resolved, counts are None so a required
    # FP/FN gate fails as missing — never a vacuous zero.
    pos_label, neg_label = _resolve_outcome_labels(classes, opts.get("pos_label"))

    fp = fn = None
    if pos_label is not None:
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != pos_label and p == pos_label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == pos_label and p != pos_label)

    # crude calibration: predicted confidence vs accuracy bin
    conf_acc_bins = []
    if proba_dict and pos_label in proba_dict:
        pos_p = proba_dict[pos_label]
        for lo in [0.0, 0.5, 0.8]:
            hi = lo + 0.2 if lo < 0.9 else 1.01
            idxs = [i for i, p in enumerate(pos_p) if lo <= p < hi]
            if idxs:
                bin_acc = sum(1 for i in idxs if y_pred[i] == y_true[i]) / len(idxs)
                bin_conf = sum(pos_p[i] for i in idxs) / len(idxs)
                conf_acc_bins.append({"range": [round(lo, 2), round(hi, 2)], "acc": round(bin_acc, 3), "conf": round(bin_conf, 3)})
    cal_gap = max((abs(b["acc"] - b["conf"]) for b in conf_acc_bins), default=None)

    confusion = confusion_matrix(y_true, y_pred, labels=classes).tolist()

    return {
        "metrics": {
            "accuracy": round(acc, 4),
            "precision_macro": round(prec, 4),
            "recall_macro": round(rec, 4),
            "f1_macro": round(f1, 4),
        },
        "outcome": {
            "pos_label": pos_label,
            "neg_label": neg_label,
            "false_positives": int(fp) if fp is not None else None,
            "false_negatives": int(fn) if fn is not None else None,
            "n_test": int(len(y_true)),
            **({} if pos_label is not None else {"indeterminate": (
                f"cannot infer positive class from labels {sorted(str(c) for c in classes)}; "
                "pass pos_label to evaluate() or use a recognized vocabulary"
            )}),
        },
        "classes": classes,
        "confusion_matrix": confusion,
        "calibration": {"bins": conf_acc_bins, "max_abs_conf_accuracy_gap": cal_gap},
        "seed": seed,
        "features": features,
    }


class HoldingEvaluationAdapter:
    name = "evaluator"
    modality = "tabular"

    def config(self) -> Dict[str, Any]:
        return {"modality": self.modality}

    def evaluate(self, model: Dict[str, Any], splits: Dict[str, Any], seed: int = 0, **opts: Any) -> Dict[str, Any]:
        return evaluate_candidate(model, splits, seed=seed, **opts)


# =========================================================================== #
# Seeded candidate execution: train+evaluate across multiple seeds
# =========================================================================== #
def execute_candidates(
    splits: Dict[str, Any],
    contract: DatasetContract,
    features: List[str],
    trainer: "LogisticBaselineTrainer",
    evaluator: "HoldingEvaluationAdapter",
    seeds: List[int],
    data: Optional[Dict[str, Any]] = None,
    **opts: Any,
) -> Dict[str, Any]:
    """Train + evaluate one candidate per seed. Returns per-seed results and aggregates.

    When ``data`` is supplied, each seed re-generates the contract split with that seed
    so the seed-uncertainty spread includes partition variance — otherwise convex
    models (one optimum regardless of init) report a meaningless std of 0.0. Without
    ``data`` the provided ``splits`` are reused for every seed (legacy behaviour).
    A per-seed split that fails its non-bypassable assertions contributes no
    evaluation and is recorded as ``split_failed``.
    """
    per_seed: List[Dict[str, Any]] = []
    for s in seeds:
        seed_splits = splits
        split_seed = None
        if data is not None:
            seed_splits, sres = splitting_mod.generate_split(data, contract, seed=s)
            split_seed = s
            if not sres.passed:
                per_seed.append({"seed": s, "split_seed": s, "split_failed": True,
                                 "violations": sres.violations})
                continue
        model = trainer.train(seed_splits, features, seed=s, label_field=contract.label_field)
        ev = evaluator.evaluate(model, seed_splits, seed=s)
        per_seed.append({"seed": s, "split_seed": split_seed, "evaluation": ev,
                         "n_train": model.get("n_train")})
    # seed uncertainty: std of accuracy across seeds
    accs = [r.get("evaluation", {}).get("metrics", {}).get("accuracy") for r in per_seed]
    accs = [a for a in accs if a is not None]
    seed_std = float(np.std(accs)) if accs else 0.0
    return {
        "seeds": seeds,
        "per_seed": per_seed,
        "seed_uncertainty": {
            "accuracy_std": round(seed_std, 6),
            "accuracy_mean": round(float(np.mean(accs)) if accs else 0.0, 6),
            "n_seeds": len(seeds),
        },
    }


# register baseline adapters
register_adapter("ingestion", "tabular_jsonl", TabularJSONLIngestion)
register_adapter("split", "group_aware", GroupAwareSplitAdapter)
register_adapter("training", "logistic_baseline", LogisticBaselineTrainer)
register_adapter("evaluation", "evaluator", HoldingEvaluationAdapter)
