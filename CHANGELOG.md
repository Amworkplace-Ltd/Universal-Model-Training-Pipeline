# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-08-04

Hardening release driven by dogfooding a real 29.5k-row safety corpus through the
pipeline. All three defects it surfaced are fixed; the promotion gate model gains a
calibration ceiling.

### Added

- **`calibration_gap_max`** in the promotion policy: bounds the evaluation's
  max |confidence − accuracy| calibration-bin gap as a hard gate, failing closed when
  the gap is absent. Previously `calibration_required` only checked presence.

### Fixed

- **Fail-closed FP/FN outcome counting.** The evaluation adapter's positive-class
  inference only recognized a narrow negative-marker vocabulary; for class names like
  `attack`/`benign` it resolved both labels to the same class, silently emitted
  `FP=0, FN=0`, and let a required `outcome.false_negatives` gate pass vacuously.
  Inference now uses positive+negative marker sets, accepts an explicit `pos_label`
  override, and yields `None` counts for unresolvable vocabularies — which a required
  gate treats as a missing metric and fails.
- **Meaningful seed uncertainty.** `execute_candidates` reused one fixed split for
  every seed, so convex models (single optimum regardless of init) always reported
  `accuracy_std = 0.0` and the seed-uncertainty gate measured nothing. Each seed now
  re-generates the contract split with that seed (partition variance included); a
  per-seed split failing its non-bypassable assertions contributes no evaluation and
  is recorded as `split_failed`.

## [0.1.0] - 2026-08-04

Initial release: a no-UI, CLI-only control plane that turns raw JSONL data into a
versioned, validated, reproducible model candidate and refuses promotion when any
required gate fails.

### Added

- Fixed pipeline `load → validate → feature-check → split → leakage-probe →
  candidates (train + evaluate × seeds) → gate_check`, emitting one versioned JSON
  artifact per stage plus auto-generated dataset and model cards.
- Versioned YAML **dataset contracts**: schema with field roles and PII/secret flags,
  label taxonomy with allowed sources and per-source confidence floors, quality
  thresholds (missingness, duplicates, class balance, label conflicts), regex PII
  content scans, group-aware split constraints, and dataset lineage.
- Versioned YAML **promotion policies**: metric gates, required lineage, calibration
  requirement, seed-uncertainty ceiling, and hard latency/memory/cost limits — with
  no override, skip, or force fields anywhere in the format.
- **Non-bypassable `gate_check`**: a missing required metric fails; declared secret
  columns must be absent from the data (masking is not sufficient); every label class
  must be covered.
- **Group-aware, stratified, seeded splits** with hard `no_overlap` assertions and
  per-split class-coverage checks; largest-remainder apportionment guarantees every
  split its ratio share of each label bucket.
- **Leakage shortcut probe**: random-forest importance heuristic flagging any single
  feature carrying ≥80% of total importance.
- Seeded sklearn **logistic baseline trainer** and holding-set **evaluator** (metrics,
  FP/FN outcomes, calibration bins); multi-seed candidate execution with
  seed-uncertainty quantification.
- **Advisory-only frontier proposal queue**: proposals can never final-label, never
  self-certify, and never satisfy a promotion gate.
- Pluggable adapter protocols (`IngestionAdapter`, `SplitAdapter`, `TrainingAdapter`,
  `EvaluationAdapter`, `GateAdapter`) with a name-based registry for future
  vision/text/RAG/agent modalities.
- CLI commands `validate`, `split`, `feature-check`, `leakage-probe`, `candidates`,
  `cards`, `gate-check`, `run`; `--out` file emission; `--fail-on-refuse` on `run` and
  `gate-check` for CI-friendly non-zero exits on refusal.
- Runnable example: grouped, provenance-tagged session dataset plus dataset/promotion
  policies that promote end-to-end out of the box.
- Test suite: 58 tests covering contracts, split leakage and stratification, shortcut
  gates, feature mismatch, promotion refusal, frontier advisory enforcement, CLI exit
  codes, and the full pipeline.

### Fixed (during pre-release hardening)

- Stratified group splitting previously degenerated into sort-by-label (a per-key
  reseeded RNG returned a constant), which could leave validation/test splits
  class-empty for single-label groups; replaced with seeded shuffle + per-label
  largest-remainder apportionment.
- Ungrouped (row-level) splitting misused cumulative ratios as per-split ratios,
  starving the final split to empty; now shares the same apportionment helper.
- Example dataset/policy were mutually unsatisfiable (declared secret column present
  in data; `no_overlap` column shared across groups; invalid YAML regex escape); the
  shipped example now promotes cleanly.

[0.1.1]: https://github.com/Amworkplace-Ltd/Universal-Model-Training-Pipeline/releases/tag/v0.1.1
[0.1.0]: https://github.com/Amworkplace-Ltd/Universal-Model-Training-Pipeline/tree/main/CHANGELOG.md
