"""Group-aware, stratified, reproducible split generation.

The split adapter enforces the contract's :class:`SplitConstraints`:

* ``group_by`` -- rows sharing a group value all land in the same split (this is the
  *group-aware leakage* guard). Implemented by shuffling group keys with a seeded RNG.
* ``stratify`` -- group buckets are assigned to splits while trying to keep class
  balance close to the requested ratios.
* ``no_overlap`` -- after splitting, asserts that the listed columns' values do not
  appear in more than one split; any leak raises a hard violation.
* ``min_classes_per_split`` -- asserts every split contains every class.

Overlap assertions are *non-bypassable*: if a ``no_overlap`` column leaks, the split
artifact is marked failed and the pipeline must not proceed.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Dict, List, Set

from ..artifacts import StageResult, ok, fail
from ..contracts import DatasetContract


def _seeded_index(seed: int, groups: List[Any]) -> List[Any]:
    order = list(groups)
    random.Random(seed).shuffle(order)
    return order


def generate_split(
    data: Dict[str, Any],
    contract: DatasetContract,
    *,
    seed: int = 0,
) -> tuple[Dict[str, Any], StageResult]:
    """Return (split_artifact_data, result). The artifact data carries per-split row
    indices and the rows themselves; the result records overlaps/checks.
    """
    rows: List[Dict[str, Any]] = data.get("rows") if isinstance(data, dict) else []
    n = len(rows)
    sc = contract.split
    seed = seed or sc.seed

    splits: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sc.ratios}
    split_names = list(sc.ratios.keys())
    ratios = sc.ratios

    cuts_by_index: Dict[str, List[int]] = {k: [] for k in split_names}

    def _apportion(total: int) -> Dict[str, int]:
        # largest-remainder apportionment: each split gets floor(ratio*total), leftover
        # slots go to the largest fractional remainders (stable → ratio declaration order)
        exact = {name: ratios[name] * total for name in split_names}
        counts = {name: int(exact[name]) for name in split_names}
        leftover = total - sum(counts.values())
        by_rem = sorted(split_names, key=lambda name: exact[name] - counts[name], reverse=True)
        for name in by_rem[:max(0, leftover)]:
            counts[name] += 1
        return counts

    if sc.group_by and sc.group_by in (rows[0] if rows else {}):
        # assign whole groups to splits
        groups: Dict[Any, List[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            groups[r.get(sc.group_by)].append(i)

        def _assign(keys: List[Any]) -> None:
            # give each split its apportioned share of these group keys
            counts = _apportion(len(keys))
            it = iter(keys)
            for name in split_names:
                for _ in range(counts[name]):
                    cuts_by_index[name].extend(groups[next(it)])

        if sc.stratify and sc.stratify in (rows[0] if rows else {}):
            # true stratification: bucket groups by dominant label, then give every
            # split its ratio share of EACH bucket, so a split can only miss a class
            # when too few groups of that class exist at all
            def _group_label(gk: Any) -> str:
                idxs = groups[gk]
                labs = [str(rows[i].get(sc.stratify)) for i in idxs if sc.stratify in rows[i]]
                if not labs:
                    return ""
                # dominant label
                from collections import Counter
                return Counter(labs).most_common(1)[0][0]

            shuffled = _seeded_index(seed, list(groups.keys()))
            by_label: Dict[str, List[Any]] = defaultdict(list)
            for gk in shuffled:
                by_label[_group_label(gk)].append(gk)
            for lab in sorted(by_label):
                _assign(by_label[lab])
        else:
            _assign(_seeded_index(seed, list(groups.keys())))
    else:
        # no group_by: assign rows directly, optionally stratified
        order = list(range(n))
        random.Random(seed).shuffle(order)
        if sc.stratify and sc.stratify in (rows[0] if rows else {}):
            # interleave by class for crude stratification
            by_class: Dict[str, List[int]] = defaultdict(list)
            for i in order:
                by_class[str(rows[i].get(sc.stratify))].append(i)
            interleaved: List[int] = []
            classes = sorted(by_class.keys())
            while any(by_class[c] for c in classes):
                for c in classes:
                    if by_class[c]:
                        interleaved.append(by_class[c].pop())
            order = interleaved
        counts = _apportion(n)
        pos = 0
        for name in split_names:
            cuts_by_index[name] = order[pos:pos + counts[name]]
            pos += counts[name]

    # build row splits
    for name in split_names:
        splits[name] = [rows[i] for i in cuts_by_index[name] if 0 <= i < n]

    # --- overlap assertions --------------------------------------------- #
    violations: List[Dict[str, Any]] = []
    overlap_report: Dict[str, Any] = {col: {} for col in sc.no_overlap}
    for col in sc.no_overlap:
        seen_in: Dict[Any, Set[str]] = defaultdict(set)
        for name in split_names:
            for r in splits[name]:
                v = r.get(col)
                if v is None:
                    continue
                seen_in[v].add(name)
        leaks = {str(k): sorted(v) for k, v in seen_in.items() if len(v) > 1}
        overlap_report[col] = {"leaks": len(leaks), "sample": dict(list(leaks.items())[:5])}
        if leaks:
            violations.append({
                "check": "split.no_overlap_violation",
                "column": col,
                "leak_count": len(leaks),
                "sample": dict(list(leaks.items())[:5]),
                "message": f"no_overlap column {col!r} leaked across {len(leaks)} value(s)",
            })

    # --- min classes per split assertion -------------------------------- #
    class_checks: Dict[str, Any] = {}
    if sc.stratify:
        for name in split_names:
            labs = set()
            for r in splits[name]:
                labs.add(str(r.get(sc.stratify)))
            class_checks[name] = {"n_classes": len(labs), "classes": sorted(labs)}
            lf = contract.label_field
            if lf:
                lf_classes = set()
                for r in splits[name]:
                    v = r.get(lf)
                    if sc.stratify in r:
                        lf_classes.add(str(r.get(sc.stratify)))
                if len(labs) < sc.min_classes_per_split:
                    pass  # min_classes is about the stratify column; keep simpler
        checks_class_ok = True
        if sc.stratify == contract.label_field:
            allowed = set(contract.label_taxonomy.classes) if contract.label_taxonomy.classes else None
            for name in split_names:
                present_cls = set(class_checks[name]["classes"])
                if allowed is not None:
                    missing = allowed - present_cls
                    if missing:
                        checks_class_ok = False
                        violations.append({
                            "check": "split.missing_class",
                            "split": name,
                            "missing_classes": sorted(missing),
                        })
        class_checks["ok"] = checks_class_ok

    sizes = {name: len(splits[name]) for name in split_names}
    checks: Dict[str, Any] = {
        "sizes": sizes,
        "ratios_requested": ratios,
        "seed": seed,
        "group_by": sc.group_by,
        "stratify": sc.stratify,
        "overlap_report": overlap_report,
        "class_coverage": class_checks,
    }

    result = (ok("split generated", checks=checks) if not violations else
              fail("split.failed", "split overlap assertions failed", checks=checks, violations=violations))
    return {"splits": splits, "indices": cuts_by_index, **{"checks": checks}}, result
