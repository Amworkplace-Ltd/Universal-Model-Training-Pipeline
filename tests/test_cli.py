"""CLI behavior tests: JSON emission and CI-friendly exit codes.

The verdict of every command lives in the emitted JSON artifact. By default the
process exits 0 even on a refused promotion (so scripted consumers parse the JSON);
``--fail-on-refuse`` opts ``run`` / ``gate-check`` into a non-zero exit code when the
candidate is refused, so a bare CI step can gate on the process result.
"""

from __future__ import annotations

import json

from training_pipeline.cli import main


DATASET_POLICY = """\
name: cli_test
version: "1"
schema:
- {name: row_id, dtype: str, role: id, required: true}
- {name: session_id, dtype: str, role: group, required: true}
- {name: f1, dtype: float, role: feature, nullable: true}
- {name: f2, dtype: float, role: feature, nullable: true}
- {name: label, dtype: str, role: label, required: true, allowed_values: ["ok", "bad"]}
- {name: source, dtype: str, role: metadata}
- {name: confidence, dtype: float, role: metadata}
- {name: reviewer, dtype: str, role: metadata}
- {name: timestamp, dtype: str, role: metadata}
- {name: rationale, dtype: str, role: metadata}
label_taxonomy:
  field: label
  classes: ["ok", "bad"]
  allowed_sources: ["human"]
quality:
  require_provenance: true
  provenance_fields: ["source", "confidence", "reviewer", "timestamp", "rationale"]
  max_missing_fraction: 1.0
  max_duplicate_fraction: 1.0
  min_class_balance_ratio: 0.0
  label_conflict_allowed: true
split:
  group_by: session_id
  stratify: label
  no_overlap: [session_id]
  ratios: {train: 0.7, validation: 0.15, test: 0.15}
  seed: 0
  min_classes_per_split: 1
features: [f1, f2]
__LINEAGE__
"""

LINEAGE_OK = """\
lineage:
- {source_type: source, source_ref: "synthetic://cli_test", version: "1"}
- {source_type: reviewer, source_ref: "team"}
"""

LINEAGE_EMPTY = "lineage: []\n"

PROMOTION_POLICY = """\
gates:
- {name: min_acc, metric: metrics.accuracy, op: ">=", threshold: 0.0, required: true}
required_lineage: ["source"]
calibration_required: false
"""


def _write_inputs(tmp_path, *, lineage_ok: bool):
    contract = tmp_path / "contract.yaml"
    contract.write_text(
        DATASET_POLICY.replace("__LINEAGE__", LINEAGE_OK if lineage_ok else LINEAGE_EMPTY),
        encoding="utf-8",
    )
    promo = tmp_path / "promotion.yaml"
    promo.write_text(PROMOTION_POLICY, encoding="utf-8")
    data = tmp_path / "data.jsonl"
    with open(data, "w", encoding="utf-8") as fh:
        for g in range(20):
            lab = "ok" if g % 2 == 0 else "bad"
            for i in range(3):
                fh.write(json.dumps({
                    "row_id": f"r{g}_{i}", "session_id": f"sess{g}",
                    "f1": float(g), "f2": float(i), "label": lab,
                    "source": "human", "confidence": 1.0, "reviewer": "alice",
                    "timestamp": "2024-01-01T00:00:00Z", "rationale": "reviewed",
                }) + "\n")
    return str(contract), str(promo), str(data)


def _run_args(contract, promo, data, out, *extra):
    return ["run", "--contract", contract, "--promotion-policy", promo,
            "--data", data, "--out", out, *extra]


def test_run_refusal_exits_nonzero_with_fail_on_refuse(tmp_path):
    contract, promo, data = _write_inputs(tmp_path, lineage_ok=False)
    out = str(tmp_path / "out.json")
    rc = main(_run_args(contract, promo, data, out, "--fail-on-refuse"))
    assert rc == 1
    assert json.load(open(out))["promoted"] is False


def test_run_refusal_exits_zero_without_flag(tmp_path):
    """Back-compat: without the flag the verdict lives only in the JSON."""
    contract, promo, data = _write_inputs(tmp_path, lineage_ok=False)
    out = str(tmp_path / "out.json")
    rc = main(_run_args(contract, promo, data, out))
    assert rc == 0
    assert json.load(open(out))["promoted"] is False


def test_run_promotion_exits_zero_with_fail_on_refuse(tmp_path):
    contract, promo, data = _write_inputs(tmp_path, lineage_ok=True)
    out = str(tmp_path / "out.json")
    rc = main(_run_args(contract, promo, data, out, "--fail-on-refuse"))
    assert rc == 0
    assert json.load(open(out))["promoted"] is True


def test_gate_check_refusal_exit_codes(tmp_path):
    """gate-check on an evaluation missing a required metric: refused either way;
    exit code 1 only with --fail-on-refuse."""
    contract, promo, _ = _write_inputs(tmp_path, lineage_ok=True)
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_text(json.dumps({"metrics": {}}), encoding="utf-8")
    out = str(tmp_path / "gate.json")
    base = ["gate-check", "--contract", contract, "--promotion-policy", promo,
            "--evaluation", str(evaluation), "--out", out]
    assert main(base) == 0
    assert json.load(open(out))["result"]["status"] == "failed"
    assert main([*base, "--fail-on-refuse"]) == 1
