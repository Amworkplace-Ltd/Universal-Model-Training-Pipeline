# training-pipeline v0.1.0

First release of **training-pipeline** — a minimal, no-UI Python control plane that
turns raw JSONL data into a versioned, validated, reproducible model candidate and
**refuses promotion when any required gate fails**. No override, no skip flag, no
`--force`: the refusal is the product.

## Highlights

- **Fixed, auditable pipeline** — `load → validate → feature-check → split →
  leakage-probe → candidates (train + evaluate × seeds) → gate_check`, one versioned
  JSON artifact per stage, plus auto-generated dataset and model cards.
- **Declarative, versioned YAML policies** — dataset contracts (schema roles,
  PII/secret flags, label taxonomy + provenance rules, quality thresholds, split
  constraints, lineage) and promotion policies (metric gates, required lineage,
  calibration, seed-uncertainty ceiling, latency/memory/cost limits).
- **Non-bypassable gates** — a missing required metric fails; declared secret columns
  must be absent (masking is not sufficient); every label class must be covered.
- **Leakage-safe splits** — group-aware, stratified, seeded, with hard `no_overlap`
  assertions and per-split class coverage; plus a random-forest shortcut probe that
  flags any single feature carrying ≥80% of importance.
- **Frontier/LLM assistance is advisory only** — proposals can never final-label,
  never self-certify, and never satisfy a gate; enforced in code and tests.
- **Pluggable adapters** — protocol + registry design so vision/text/RAG/agent
  modalities slot in without touching pipeline or gate code.
- **CI-friendly CLI** — 8 commands emitting plain JSON; `--fail-on-refuse` on
  `run`/`gate-check` for non-zero exits on refusal.

## Verification

- 58/58 tests passing (contracts, split leakage + stratification, shortcut gates,
  feature mismatch, promotion refusal, frontier advisory enforcement, CLI exit
  codes, end-to-end pipeline).
- The built wheel was installed into a clean virtual environment and the shipped
  example promoted end-to-end (`promoted: true`, all 7 stages ok) via the
  `training-pipeline` console script.

## Install

```bash
pip install training_pipeline-0.1.0-py3-none-any.whl
```

## Checksums (SHA-256)

```
644022f4c2e86e55b2653a4d376206bb1bd02aefb8a413d7b92f04a6499f8710  training_pipeline-0.1.0-py3-none-any.whl
426cec8f7fae5276797909cce0d6dbe713d8bf68fe552e49e07d3d88dc5c328f  training_pipeline-0.1.0.tar.gz
```

See [CHANGELOG.md](CHANGELOG.md) for the full list of changes and
[product.md](product.md) for product positioning, design invariants, and the roadmap.
