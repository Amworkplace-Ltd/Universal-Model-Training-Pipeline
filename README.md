# Universal Model Training Pipeline

**A minimal, no-UI control plane for ML training quality, evaluation, and promotion —
where the refusal is the product.** (Python package: `training-pipeline`.)

`training-pipeline` sits between your data and your model registry and decides one
thing: **may this candidate be promoted?** A candidate that cannot prove — in
machine-checkable JSON artifacts — that it passed every required data-quality,
leakage, lineage, and behaviour gate is not promoted. There is no override, no skip
flag, no `--force`.

It is *not* a training framework, experiment tracker, or model registry. It is the
policy and gate layer those systems are missing.

## Why

- **"Works on my notebook" is not evidence.** Every stage emits a versioned JSON
  artifact with structured checks and violations, so a promotion decision is
  reproducible and auditable.
- **Leakage is an architecture problem, not a vibe.** Splits are group-aware,
  stratified, and seeded, with hard `no_overlap` assertions; a cheap random-forest
  probe flags single features carrying ≥80% of importance (classic shortcut/leak).
- **Label quality is part of the contract.** Provenance (source, confidence, reviewer,
  timestamp, rationale), label taxonomies, per-source confidence floors, and
  cross-group label-conflict detection are all validated before training.
- **Frontier/LLM assistance stays advisory.** A frontier model can propose entries for
  a human review queue; it can never final-label, never self-certify, and never
  satisfy a promotion gate. This boundary is enforced in code and covered by tests.

## Install

Requires Python ≥ 3.10.

From source:

```bash
git clone https://github.com/Amworkplace-Ltd/Universal-Model-Training-Pipeline.git
```

```bash
pip install .
```

For development (tests):

```bash
pip install -e ".[dev]"
```

Or install the wheel attached to a
[GitHub release](https://github.com/Amworkplace-Ltd/Universal-Model-Training-Pipeline/releases):

```bash
pip install training_pipeline-0.1.1-py3-none-any.whl
```

## Quickstart

The repository ships a runnable example: 120 grouped, provenance-tagged JSONL rows
plus a dataset contract and a promotion policy.

```bash
training-pipeline run --contract examples/dataset_policy.example.yaml --promotion-policy examples/promotion_policy.example.yaml --data examples/example_sessions.jsonl --seeds "1,2,3" --latency-p99-ms 50 --memory-mb 512 --cost-per-1k 0.1 --out result.json
```

`result.json` contains one artifact per stage, an auto-generated dataset card and
model card, and the verdict:

```json
{ "promoted": true }
```

Break the contract (add a declared secret column to the data, leak a group across
splits, drop lineage) and the same command returns `"promoted": false` with the exact
violations — that refusal is the point.

### Pipeline stages

```
load → validate → feature-check → split → leakage-probe → candidates (train + evaluate × seeds) → gate_check
```

| Command | Emits |
|---------|-------|
| `validate` | contract validation artifact (schema, missingness, duplicates, class balance, provenance, PII/secret scan, lineage) |
| `split` | group-aware split artifact with `no_overlap` and class-coverage assertions |
| `feature-check` | feature compatibility artifact (unknown/PII/secret/role misuse) |
| `leakage-probe` | random-forest importance shortcut probe |
| `candidates` | multi-seed train/eval artifact with seed-uncertainty stats |
| `cards` | auto-generated dataset + model cards |
| `gate-check` | promotion decision artifact for a stored evaluation |
| `run` | full pipeline: all artifacts + cards + `promoted` verdict |

Every command prints one JSON document to stdout, or writes it with `--out <file>`.

### CI usage

By default the process exits `0` even when promotion is refused — the verdict lives in
the JSON. For a bare CI gate, opt into exit codes with `--fail-on-refuse` (available
on `run` and `gate-check`):

```bash
training-pipeline run --contract contract.yaml --promotion-policy promotion.yaml --data data.jsonl --seeds "1,2,3" --out result.json --fail-on-refuse
```

The step fails iff the candidate is refused; `result.json` records why.

## Declarative policies

Behaviour is driven by two versioned YAML files, not code:

- **Dataset contract** ([examples/dataset_policy.example.yaml](examples/dataset_policy.example.yaml)) —
  schema with field roles (`id|group|metadata|feature|label`) and `pii`/`secret`
  flags, label taxonomy with allowed sources and confidence floors, quality
  thresholds, group-aware split constraints, and dataset lineage.
- **Promotion policy** ([examples/promotion_policy.example.yaml](examples/promotion_policy.example.yaml)) —
  metric gates (`accuracy >= 0.5`, `false_negatives < 5`, …), required lineage,
  calibration requirement, seed-uncertainty ceiling, and hard latency/memory/cost
  limits.

A gate whose required metric is missing from the evaluation **fails** — silence is
not permission. Declared secret columns must be **absent** from the data entirely;
masking is not sufficient.

## Extending to your own models and modalities

The pipeline dispatches through small protocols and a registry — new adapters slot in
without touching pipeline or gate code:

```python
from training_pipeline.adapters import register_adapter

class MyTrainer:
    name = "my_model"
    modality = "tabular"
    def config(self): return {"modality": self.modality}
    def train(self, splits, features, seed=0, label_field="label", **opts):
        ...  # deterministic given seed
        return {"model_obj": model, "features": features, "label_field": label_field, ...}

register_adapter("training", "my_model", MyTrainer)
```

Then select it: `training-pipeline run ... --training my_model`. The same pattern
covers ingestion, splitting, and evaluation (`IngestionAdapter`, `SplitAdapter`,
`EvaluationAdapter`). Vision / text / RAG / agent modalities are designed to arrive
this way — see the [roadmap](product.md#13-phased-roadmap).

## Development

```bash
python -m pytest -q
```

The suite (67 tests) covers contract validation, split leakage and stratification,
shortcut-gate failures, feature mismatch, promotion refusal, FP/FN outcome semantics,
seed-uncertainty realism, calibration gating, frontier advisory enforcement, CLI exit
codes, and the end-to-end pipeline.

## Project layout

```
src/training_pipeline/
├── artifacts.py          # JSON artifact envelope + StageResult
├── contracts.py          # DatasetContract / FieldSpec / taxonomy / split constraints
├── policy.py             # versioned YAML → DatasetPolicy / PromotionPolicy
├── promotion.py          # non-bypassable gate_check
├── pipeline.py           # fixed-sequence orchestrator
├── cards.py              # auto-generated dataset / model cards
├── frontier.py           # advisory-only frontier proposal queue
├── cli.py                # thin CLI dispatcher
└── adapters/
    ├── __init__.py       # adapter protocols + registry
    ├── validation.py     # contract validation checks
    ├── splitting.py      # group-aware stratified seeded splits
    └── tabular.py        # JSONL ingestion, sklearn baseline, evaluator, probes
```

See [product.md](product.md) for full product positioning, the gate model, design
invariants, and the phased roadmap.

## License

[Apache-2.0](LICENSE)
