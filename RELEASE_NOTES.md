# training-pipeline v0.1.1

First published release of **training-pipeline** — a minimal, no-UI Python control
plane that turns raw JSONL data into a versioned, validated, reproducible model
candidate and **refuses promotion when any required gate fails**. No override, no
skip flag, no `--force`: the refusal is the product.

v0.1.1 supersedes the unpublished v0.1.0 tag with three hardening changes found by
dogfooding a real 29,522-row safety corpus through the full pipeline.

## Hardening in 0.1.1 (real-corpus driven)

- **Fail-closed FP/FN counting** — positive-class inference now understands common
  safety vocabularies (`attack`/`benign`, `ok`/`bad`, …), accepts an explicit
  `pos_label`, and yields `None` for unresolvable label sets so a required FP/FN gate
  fails as missing instead of passing on a phantom `0`.
- **Meaningful seed uncertainty** — each seed re-generates the contract split, so the
  reported spread includes partition variance (convex models no longer report an
  automatic 0.0).
- **`calibration_gap_max`** — promotion policies can now bound the
  |confidence − accuracy| calibration-bin gap as a hard, fail-closed gate.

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

- 67/67 tests passing (contracts, split leakage + stratification, shortcut gates,
  feature mismatch, promotion refusal, FP/FN outcome semantics, seed-uncertainty
  realism, calibration gating, frontier advisory enforcement, CLI exit codes,
  end-to-end pipeline).
- The built wheel was installed into a clean virtual environment and the shipped
  example promoted end-to-end (`promoted: true`, all 7 stages ok, exit 0) via the
  `training-pipeline` console script.
- Dogfooded on a real 29.5k-row safety corpus: the strict contract correctly refused
  (missing review provenance), and the honest run refused promotion on accuracy,
  recall, false-negative, and calibration gates — with every number real.

## Install

```bash
pip install training_pipeline-0.1.1-py3-none-any.whl
```

## Checksums (SHA-256)

```
6a64990eeba8db4af34b1f286c5a6450f20b8039a1848a51979811b346b8b1e5  training_pipeline-0.1.1-py3-none-any.whl
dfabc96dde6880389828231522a98df14ba6cf55f27bcf7d601006b06b5497a4  training_pipeline-0.1.1.tar.gz
```

See [CHANGELOG.md](CHANGELOG.md) for the full list of changes and
[product.md](product.md) for product positioning, design invariants, and the roadmap.
