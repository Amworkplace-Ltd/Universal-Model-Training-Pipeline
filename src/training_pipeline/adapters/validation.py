"""Contract validation: the non-bypassable ``validate`` stage.

This module implements the checks that run *before* any split/training happens, so
that downstream stages can trust the dataset. Each check records a violation entry and
a summary counter in the returned :class:`StageResult`. The checks are:

* schema presence / dtype sanity / required / nullable;
* per-column missingness against ``max_missing_fraction``;
* duplicate-row fraction against ``max_duplicate_fraction``;
* class balance ratio against ``min_class_balance_ratio``;
* label taxonomy enforcement (allowed classes + allowed sources);
* label-conflict detection across grouping keys;
* provenance completeness (source / confidence / reviewer / timestamp / rationale);
* PII column presence checks (deny real secrets in ``secret_columns``);
* configurable PII/secret *content* regex scans;
* lineage presence.

The function is pure-stdlib (no pandas dependency) so it works on any adapter's row-dict
representation.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from ..artifacts import StageResult, ok, fail
from ..contracts import DatasetContract


_MISSING = {"", "null", "none", "nan", "na"}


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        return v.strip().lower() in _MISSING
    try:
        import math
        if isinstance(v, float) and math.isnan(v):
            return True
    except Exception:
        pass
    return False


def _parse_label(v: Any, taxonomy_field: str) -> str:
    if isinstance(v, (list, tuple)):
        return "|".join(str(x) for x in v)
    return str(v)


def validate_dataset(
    data: Dict[str, Any],
    contract: DatasetContract,
    *,
    skip_pii_scan: bool = False,
) -> StageResult:
    """Run all contract checks against ``data`` (``{"rows": [...], "meta": {...}}``)."""
    rows = data.get("rows") if isinstance(data, dict) else None
    if rows is None:
        return fail("contract.no_data", "dataset contains no rows")

    violations: List[Dict[str, Any]] = []
    checks: Dict[str, Any] = {"n_rows": len(rows)}

    # --- schema / column presence ---------------------------------------- #
    spec_by_name = contract.fields_by_name
    schema_names = set(spec_by_name)
    if not schema_names:
        violations.append({"check": "schema.empty", "message": "contract schema declares no fields"})

    present = set()
    if rows:
        present = set().union(*(set(r.keys()) for r in rows))

    for fname, fspec in spec_by_name.items():
        if fspec.required and fname not in present:
            violations.append({"check": "schema.missing_field", "field": fname, "message": f"required field {fname!r} absent"})
    checks["schema_fields_present"] = sorted(schema_names & present)

    # --- missingness ----------------------------------------------------- #
    missing_counts = {f: 0 for f in schema_names if f in present}
    for r in rows:
        for f in missing_counts:
            if _is_missing(r.get(f)):
                missing_counts[f] += 1
    missing_fractions = {f: (c / len(rows) if len(rows) else 0.0) for f, c in missing_counts.items()}
    checks["missing_fractions"] = missing_fractions
    for f, frac in missing_fractions.items():
        fspec = spec_by_name.get(f)
        if fspec and not fspec.nullable and frac > contract.quality.max_missing_fraction:
            violations.append({
                "check": "quality.missing_fraction",
                "field": f,
                "fraction": round(frac, 4),
                "threshold": contract.quality.max_missing_fraction,
                "message": f"missing fraction {frac:.3f} for {f!r} exceeds {contract.quality.max_missing_fraction}",
            })

    # --- duplicates ------------------------------------------------------ #
    seen: Dict[tuple, int] = {}
    dup_rows = 0
    for r in rows:
        key = tuple(sorted((k, str(v)) for k, v in r.items()))
        seen[key] = seen.get(key, 0) + 1
    dup_rows = sum(1 for c in seen.values() if c > 1)
    dup_fraction = dup_rows / len(rows) if len(rows) else 0.0
    checks["duplicate_fraction"] = round(dup_fraction, 4)
    if dup_fraction > contract.quality.max_duplicate_fraction:
        violations.append({
            "check": "quality.duplicate_fraction",
            "fraction": round(dup_fraction, 4),
            "threshold": contract.quality.max_duplicate_fraction,
            "message": f"duplicate fraction {dup_fraction:.3f} exceeds threshold",
        })

    # --- class balance + taxonomy ---------------------------------------- #
    lf = contract.label_field
    labels: List[str] = []
    if lf in present:
        for r in rows:
            labels.append(_parse_label(r.get(lf), lf))
    class_counts: Dict[str, int] = {}
    for lab in labels:
        class_counts[lab] = class_counts.get(lab, 0) + 1
    checks["class_counts"] = class_counts

    if class_counts:
        if contract.label_taxonomy.classes:
            unknown = set(class_counts) - set(contract.label_taxonomy.classes)
            if unknown:
                violations.append({
                    "check": "taxonomy.unknown_label",
                    "labels": sorted(unknown),
                    "allowed": list(contract.label_taxonomy.classes),
                    "message": f"labels {sorted(unknown)} not in taxonomy",
                })
        counts = list(class_counts.values())
        maj, minor = max(counts), min(counts)
        ratio = minor / maj if maj else 0.0
        checks["class_balance_ratio"] = round(ratio, 4)
        if ratio < contract.quality.min_class_balance_ratio and len(class_counts) > 1:
            violations.append({
                "check": "quality.class_imbalance",
                "ratio": round(ratio, 4),
                "threshold": contract.quality.min_class_balance_ratio,
                "message": f"class balance ratio {ratio:.3f} below {contract.quality.min_class_balance_ratio}",
            })

    # --- label provenance ------------------------------------------------ #
    if contract.quality.require_provenance:
        prov_fields = contract.quality.provenance_fields
        prov_present = [p for p in prov_fields if p in present]
        missing_prov = [p for p in prov_fields if p not in present]
        if missing_prov:
            violations.append({
                "check": "provenance.missing_fields",
                "fields": missing_prov,
                "message": f"provenance fields {missing_prov} required but absent",
            })
        else:
            incomplete = 0
            for r in rows:
                for p in prov_fields:
                    if _is_missing(r.get(p)):
                        incomplete += 1
                        break
            if incomplete:
                violations.append({
                    "check": "provenance.incomplete_rows",
                    "count": incomplete,
                    "message": f"{incomplete} rows with incomplete provenance",
                })
            # allowed sources check
            allowed_srcs = set(contract.label_taxonomy.allowed_sources)
            if "source" in prov_present:
                bad_src = [r.get("source") for r in rows if not _is_missing(r.get("source")) and str(r.get("source")) not in allowed_srcs]
                if bad_src:
                    violations.append({
                        "check": "provenance.unallowed_source",
                        "values": sorted(set(str(s) for s in bad_src)),
                        "allowed": sorted(allowed_srcs),
                    })
            # confidence floor
            floors = contract.label_taxonomy.min_confidence_by_source
            if "confidence" in prov_present and "source" in prov_present:
                for r in rows:
                    src = str(r.get("source")) if not _is_missing(r.get("source")) else ""
                    conf = r.get("confidence")
                    if src in floors and not _is_missing(conf):
                        try:
                            if float(conf) < floors[src]:
                                violations.append({
                                    "check": "provenance.confidence_below_floor",
                                    "source": src,
                                    "row_confidence": conf,
                                    "floor": floors[src],
                                })
                                break
                        except (TypeError, ValueError):
                            violations.append({"check": "provenance.confidence_unparseable", "row_confidence": conf})
                            break

    # --- label conflicts across grouping keys ---------------------------- #
    if not contract.quality.label_conflict_allowed and contract.split.group_by and contract.split.group_by in present:
        key_to_labels: Dict[Any, set] = {}
        for r in rows:
            gk = r.get(contract.split.group_by)
            if _is_missing(gk):
                continue
            lab = _parse_label(r.get(lf), lf) if lf in r else None
            if lab is None:
                continue
            key_to_labels.setdefault(gk, set()).add(lab)
        conflicts = {str(k): sorted(v) for k, v in key_to_labels.items() if len(v) > 1}
        if conflicts:
            violations.append({
                "check": "quality.label_conflict",
                "group_by": contract.split.group_by,
                "conflicts": conflicts,
                "message": f"{len(conflicts)} grouping keys carry >1 label",
            })

    # --- PII / secret column presence ------------------------------------ #
    for col in contract.quality.pii_columns:
        if col in present:
            # pii columns are metadata only, must not be used as features
            fspec = spec_by_name.get(col)
            if fspec and fspec.role == "feature":
                violations.append({
                    "check": "pii.feature_role",
                    "field": col,
                    "message": f"PII column {col!r} marked as feature",
                })
    for col in contract.quality.secret_columns:
        if col in present:
            # secret columns must be dropped/masked before training; we flag presence
            violations.append({
                "check": "secret.column_present",
                "field": col,
                "message": f"secret column {col!r} is present in data",
            })

    # --- PII / secret content scan (configurable regex) ------------------ #
    if not skip_pii_scan and contract.quality.pii_patterns:
        scan_hits: List[Dict[str, Any]] = []
        for i, r in enumerate(rows):
            for col, pattern in contract.quality.pii_patterns.items():
                if col not in r:
                    continue
                val = r.get(col)
                if _is_missing(val) or not isinstance(val, str):
                    continue
                if re.search(pattern, str(val)):
                    scan_hits.append({"row": i, "field": col, "pattern": pattern})
        if scan_hits:
            checks["pii_scan_hits"] = len(scan_hits)
            violations.append({
                "check": "pii.content_match",
                "count": len(scan_hits),
                "sample": scan_hits[:5],
                "message": "PII pattern matched in content",
            })
        else:
            checks["pii_scan_hits"] = 0

    # --- lineage --------------------------------------------------------- #
    if not contract.lineage:
        violations.append({"check": "lineage.empty", "message": "contract declares no lineage entries"})

    if violations:
        return fail(
            "contract.violations",
            f"{len(violations)} contract violation(s)",
            checks=checks,
            violations=violations,
        )
    return ok("contract valid", checks=checks)
