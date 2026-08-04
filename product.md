# Training Pipeline — ML Training Quality, Evaluation & Promotion Control Plane

> **Status:** v0.1.0 — a minimal, **no-UI**, CLI-only Python control plane that enforces
> non-bypassable quality and promotion gates before a model candidate can be promoted.
> This document describes the product as implemented today and distinguishes **MVP
> capabilities** (shipped, tested) from **future product capabilities** (roadmap).

---

## 1. Product positioning

The Training Pipeline is a **training-quality / evaluation / promotion control plane**.
It is *not* a training framework, a feature store, an experiment tracker, or a model
registry — it is the **policy and gate layer** that sits *between* those systems and
decides whether a candidate may advance.

Its central thesis is a deliberately uncomfortable one:

> A candidate that cannot prove — in immutable, machine-checkable artifacts — that it
> passed every required quality, lineage, and behaviour gate is **not promoted. There is
> no override, no skip flag, no "force" switch.** The refusal is the product.

This makes the control plane a precondition for trustworthy, auditable model releases:
every promotion is reducible to a chain of machine-checkable JSON artifacts that any
reviewer, auditor, or downstream system can replay independently (cryptographic
signing/hashing of artifacts is Phase 1 roadmap).

**Stand of the MVP.** v0.1.0 ships one fully implemented modality — **tabular / JSONL
classification with a sklearn logistic baseline** — exercised end-to-end through the
fixed pipeline and covered by 67 unit tests. Everything beyond tabular/JSONL is a
pluggable extension point with a stable contract, not yet implemented.

---

## 2. Target users and workloads

| User | How they use the control plane |
|------|--------------------------------|
| **ML / platform engineers** | Author YAML contracts and promotion policies; wire the `run` command into CI; consume JSON artifacts. |
| **Data scientists** | Run per-stage commands (`validate`, `split`, `leakage-probe`, `candidates`) during iteration to get fast, structured failure signals. |
| **Reviewers / label leads** | Read the emitted artifacts and generated **dataset / model cards** to decide what enters a human review queue. Frontier proposals land here, advisory-only. |
| **Compliance / ML governance** | Replay the immutable artifact chain for any promoted candidate; verify no gate was bypassed and that provenance is complete. |

**Reference workload (MVP).** Binary session-quality classification over grouped,
provenance-tagged JSONL rows: features `f_login_count`, `f_duration_s`, `f_error_rate`;
label `ok`/`bad`; group key `session_id`; PII column `ssn_dummy` (present as masked
metadata, content-scanned by regex); declared secret column `api_token`, which must
remain **absent** from the data — validation refuses promotion if it appears, masked
or not. See `examples/example_sessions.jsonl` and the example policies.

---

## 3. End-to-end lifecycle

The control plane enforces a single, fixed sequence. The orchestrator does not know the
modality — it talks to adapters through a registry.

```
load → validate → feature-check → split → leakage-probe → candidates (train + evaluate × seeds) → gate_check
                                                                                                      │
                                                             promotion decision (promoted: true|false)
                                                             + dataset_card + model_card
```

| Stage | What it proves | MVP adapter |
|-------|----------------|-------------|
| **load** | Rows + metadata materialize from a versioned source. | `TabularJSONLIngestion` (`tabular_jsonl`) |
| **validate** | Schema, missingness, duplicates, class balance, label taxonomy + sources, confidence floors, label-conflict across group keys, provenance completeness, PII/secret column presence + regex content scan, lineage presence. | `ContractValidationAdapter` / `validate_dataset` |
| **feature-check** | Declared features are present, typed, and compatible with the trainer. | `check_feature_compatibility` |
| **split** | Group-aware, stratified, seeded split with **non-bypassable `no_overlap` assertions** and per-split class coverage. | `GroupAwareSplitAdapter` (`group_aware`) |
| **leakage-probe** | Cheap random-forest importance shortcut that flags any single feature carrying ≥80% importance (suspected leakage / shortcut). | `leakage_probe` |
| **candidates** | Reproducible seeded training + holding-set evaluation (metrics, FP/FN outcome counts, calibration bins), one candidate per seed. | `LogisticBaselineTrainer` (`logistic_baseline`, sklearn `LogisticRegression`) + `HoldingEvaluationAdapter` (`evaluator`) via `execute_candidates` |
| **gate_check** | Every promotion gate evaluated; required lineage, calibration, seed-uncertainty, latency/memory/cost, class coverage. | `gate_check` |

Multi-seed runs (`execute_candidates`) re-generate the contract split **per seed**, so
the quantified **seed uncertainty** includes partition variance (not just model-init
variance, which is zero for convex baselines); the median-accuracy seed's evaluation
is the one submitted to the promotion gate.

---

## 4. Immutable JSON artifacts and lineage

Every stage emits an **`Artifact`**: a versioned envelope carrying `stage`, `version`,
`timestamp`, a `lineage` field (reserved pointers for stage-chaining; the orchestrator
does not auto-populate it yet — see Phase 1), free-form `meta`, and a `result` payload
(`StageResult` with `status` = `ok|failed|skipped`, `code`, `message`, `checks`,
`metrics`, `violations`).

- **Replayability today comes from determinism**: every stochastic stage takes an
  explicit seed and behaviour is driven by versioned YAML, so any reviewer can re-run
  the pipeline from the raw inputs and reproduce the identical promotion decision.
  The gate decision consumes the validation artifact and multi-seed results directly.
- `ok()` / `fail()` helpers normalize every stage outcome into the same shape.
- All artifacts are plain JSON (stdout or `--out <file>`), so they are diffable, stashable
  in any blob store, and consumable by any downstream system.

This artifact chain is the audit substrate. A promotion is not a claim — it is a
verifiable, reproducible graph of JSON (signature/hashing for tamper-evidence is
Phase 1 roadmap).

---

## 5. YAML contracts and policies

The control plane is **declarative**: behaviour is driven by two versioned YAML files,
not by code.

**Dataset contract** (`DatasetPolicy` → `DatasetContract`) — `examples/dataset_policy.example.yaml`:
- **Schema** as `FieldSpec`s with `role` (`id|group|metadata|feature|label`), `dtype`,
  `required`, `nullable`, `allowed_values`, and `pii`/`secret` flags.
- **Label taxonomy**: `classes`, `allowed_sources`, per-source `min_confidence`.
- **Quality spec**: `max_missing_fraction`, `max_duplicate_fraction`,
  `min_class_balance_ratio`, `label_conflict_allowed`, `require_provenance` +
  `provenance_fields`, `pii_columns`, `secret_columns`, `pii_patterns` (regex content scans).
- **Split constraints**: `group_by`, `stratify`, `no_overlap` columns, `ratios`, `seed`,
  `min_classes_per_split`.
- **Lineage** entries (`source_type`, `source_ref`, `version`, `description`).

**Promotion policy** (`PromotionPolicy`) — `examples/promotion_policy.example.yaml`:
- **Gates**: ordered list of `{name, metric, op, threshold, required}`. Example:
  `accuracy >= 0.5`, `false_negatives < 5`, `recall_macro >= 0.4`.
- `required_lineage` (e.g. `["source", "reviewer"]`).
- `calibration_required`, `calibration_gap_max` (hard ceiling on the
  |confidence − accuracy| bin gap, fail-closed when absent), `seed_uncertainty_max`.
- Hard resource limits: `latency_p99_max_ms`, `memory_max_mb`, `cost_per_1k_max`.

---

## 6. Non-bypassable gate model

The promotion gate is the load-bearing invariant of the product. `gate_check()`
enforces it with no escape hatches:

1. **No override / skip / force fields exist** anywhere in the policy or artifact schema.
2. **A missing required metric is a FAIL**, not a warning — silence is not permission.
3. **Required lineage** must be present; absence fails promotion.
4. **Calibration** is mandatory when `calibration_required`.
5. **Seed uncertainty** across multi-seed candidates must be ≤ `seed_uncertainty_max`.
6. **Hard resource limits** (latency p99, memory, cost per 1k) are enforced.
7. **Class coverage** — every label class must appear in the evaluated splits.
8. **Frontier proposals are advisory only** and can *never* satisfy a gate (see §7).

A candidate is `promoted: true` only if every gate passes. Otherwise the artifact
records a clear refused reason. This is deliberate friction: the control plane is the
place where "it works on my notebook" is refused entry until it can prove itself.

---

## 7. Frontier models & human-in-the-loop review — advisory only

The `FrontierProposalQueue` (`frontier.py`) is an explicit, deliberately neutered
integration boundary for frontier / LLM-assisted labeling:

- `advisory = True` — proposals are suggestions, never labels.
- `final_label` is **always `None`** — a frontier model never performs final labeling.
- `self_certifying` is **always `False`** — it can never certify an evaluation.
- `requires_human_review` is **always `True`** — every proposal routes to a human queue.
- A frontier proposal **cannot satisfy any promotion gate**. `gate_check()` records it
  at most as an advisory annotation on the decision artifact.

This separation is enforced in code and tested, so the boundary cannot erode by
convention. Today the queue is a deterministic in-memory stub; the contract is what
matters.

---

## 8. Pluggable modality adapters

New modalities are added by implementing small protocols and registering them — **the
pipeline code is unchanged**. The registry (`adapters/__init__.py`) dispatches by name.

| Protocol | Responsibility |
|----------|----------------|
| `IngestionAdapter` | `load(uri)` → `{rows, meta}` |
| `SplitAdapter` | group-aware, stratified, seeded `split(data)` |
| `TrainingAdapter` | `train(splits, features, seed)` (deterministic given seed) |
| `EvaluationAdapter` | `evaluate(model, splits, seed)` → metrics + FP/FN + calibration |
| `GateAdapter` | non-bypassable `gate_check` (shared, modality-agnostic) |

**Registered MVP adapters:** `ingestion/tabular_jsonl`, `split/group_aware`,
`training/logistic_baseline`, `evaluation/evaluator`. Vision / text / RAG / agent
modalities are future work that slot into the same four protocol slots.

---

## 9. CLI / no-UI MVP

There is **no UI in v0.1.0 by design**. The CLI is a thin dispatcher that loads YAML,
runs a stage or the whole pipeline, and emits JSON. Every command prints one JSON
document — a stage artifact, or for `cards`/`run` a package — or writes it with `--out`.
The verdict lives in the JSON; by default the process exits 0 either way, and
`--fail-on-refuse` (on `run` / `gate-check`) opts into a non-zero exit on refusal for
bare CI gating.

```
training-pipeline <command> [options]

  validate        contract validation artifact
  split           group-aware split artifact (overlap assertions)
  feature-check   feature compatibility artifact
  leakage-probe   cheap RF importance shortcut probe
  candidates      multi-seed train/eval artifact (seed uncertainty)
  cards           dataset + model cards
  gate-check      promotion decision artifact
  run             full pipeline (all artifacts + cards + promotion)
```

> Note: run via `python -m training_pipeline.cli ...` (the `training-pipeline`
> console_script is declared in `pyproject.toml` but may not be on `PATH` yet).

Full run example:
```bash
python -m training_pipeline.cli run \
  --contract examples/dataset_policy.example.yaml \
  --promotion-policy examples/promotion_policy.example.yaml \
  --data examples/example_sessions.jsonl \
  --seeds "1,2,3" \
  --latency-p99-ms 50 --memory-mb 512 --cost-per-1k 0.1
```

---

## 10. Generated dataset & model cards

`cards.py` auto-derives **dataset** and **model** cards from the emitted artifacts
(ADR-friendly JSON). Cards summarize the contract, quality findings, split guarantees,
candidate metrics, gate verdict, and lineage — i.e. they are *generated, not authored*,
so they cannot drift from the actual run. The `cards` command emits both; `run` includes
them in the final envelope.

---

## 11. Integration boundaries (what this is *not*)

The control plane deliberately stays narrow and integrates at well-defined seams:

| Boundary | Relationship | MVP status |
|----------|--------------|------------|
| **Data versioning (DVC / LakeFS)** | Consumes a versioned dataset URI; emits immutable artifacts that can be stored back. No coupling. | URI load only; no DVC/LakeFS wiring yet |
| **Experiment tracking (MLflow / W&B)** | Replaces *tracking-as-truth*: metrics live in our gated artifacts, not in a tracker. Trackers may consume our JSON as a source. | Emits JSON ready for ingestion by trackers |
| **Labeling (Label Studio / Argilla)** | Receives **advisory** frontier proposals for human review; returns reviewed labels that must still pass the contract. | `FrontierProposalQueue` stub; no live two-way sync |
| **Orchestration (Airflow / Prefect / CI)** | Calls the CLI as a step; the artifact is the handoff. The control plane is agnostic to the scheduler. | CLI-driven; orchestrator-agnostic by design |
| **Model registry** | Downstream consumer of a `promoted: true` artifact + model card. The control plane decides *whether*; the registry stores *what*. | No registry integration yet |

The unifying principle: **other tools track or store; this tool decides.** It never
cedes the promotion decision to a tracker, a registry, or an override.

---

## 12. MVP vs. future — at a glance

| Capability | MVP (v0.1.0) | Future |
|------------|:---:|:---:|
| Fixed pipeline + JSON artifacts + lineage | ✅ | — |
| YAML contracts + promotion policies | ✅ | — |
| Non-bypassable gates (no override) | ✅ | — |
| Group-aware, stratified, seeded splits (`no_overlap`) | ✅ | — |
| Contract validation (PII/secret, provenance, conflicts) | ✅ | — |
| Leakage shortcut probe (RF importance) | ✅ | — |
| Logistic baseline trainer (sklearn, seeded) | ✅ | — |
| Holding evaluation (metrics + FP/FN + calibration) | ✅ | — |
| Seed-uncertainty quantification across candidates | ✅ | — |
| Generated dataset / model cards | ✅ | — |
| Frontier proposal queue (advisory-only, enforced) | ✅ (stub) | live HITL tooling |
| Pluggable adapter protocols | ✅ | — |
| Tabular / JSONL adapter | ✅ | — |
| Vision / text / RAG / agent adapters | — | ✅ |
| CLI / no-UI | ✅ | dashboards later |
| DVC / LakeFS data versioning wiring | — | ✅ |
| MLflow / W&B metrics ingestion | — | ✅ |
| Label Studio / Argilla two-way review sync | — | ✅ |
| Model registry promotion handoff | — | ✅ |
| Live monitoring / drift / re-promotion triggers | — | ✅ |
| Enterprise governance (RBAC, signing, policy-as-code review) | — | ✅ |

---

## 13. Phased roadmap

The path is **depth-first, contract-preserving**: each phase extends the proven pipeline
without weakening the gate model.

**Phase 0 — Control-plane core (✅ shipped).**
Fixed pipeline; JSON artifacts + lineage; YAML contracts + promotion policies;
non-bypassable gates; group-aware splits; contract validation; leakage probe;
logistic baseline; holding evaluation; seed uncertainty; auto-generated cards; advisory
frontier queue; tabular/JSONL adapter. 67 tests passing.

**Phase 1 — Tabular hardening (near-term).**
Stronger leakage detection (permutation importance, target leakage heuristics); richer
calibration (ECE, reliability diagrams in the artifact); costed gate policy versioning;
artifact signature/hashing for tamper-evidence; CI reference workflow.

**Phase 2 — New modalities (contract-preserving).**
Implement `IngestionAdapter` / `SplitAdapter` / `TrainingAdapter` /
`EvaluationAdapter` for **vision** (image ingestion + splits by group/strata + a seeded
baseline trainer), **text**, and **RAG** (retrieval-aware splits that prevent
chunk/question leakage across train/eval). Pipeline and gate code unchanged.

**Phase 3 — Human-in-the-loop & tracking integration.**
Wire the advisory frontier queue to **Label Studio / Argilla** (proposal → human review
→ reviewed labels re-enter through the contract). Emit artifacts consumable by
**MLflow / W&B** as an experiment source of truth. **DVC / LakeFS** for versioned dataset
URIs and artifact storage.

**Phase 4 — Registry & monitoring.**
Hand off `promoted: true` artifacts + model cards to a **model registry**. Add live
**monitoring / drift** signals that can *trigger* a re-promotion run, but still must pass
the same non-bypassable gates — monitoring observes, it never auto-promotes around gates.

**Phase 5 — Agents & enterprise governance.**
Treat **agent systems** as a modality with adapter protocols (trajectory splits, tool-use
leakage guards). Add enterprise governance: RBAC over policy edits, signed policies,
policy-as-code review, and auditable promotion lineage across orgs.

---

## 14. Design invariants (the contract)

1. **Non-bypassable gates** — no override fields exist; a missing required metric fails.
2. **Group-aware splits** — `no_overlap` assertions are hard violations; leaked groups
   cannot enter validation/eval.
3. **Provenance-first** — every row carries source / confidence / reviewer / timestamp /
   rationale; missing provenance fails validation.
4. **PII / secret handling** — declared columns are flagged, and configurable regex
   patterns scan content.
5. **Seeded reproducibility** — all stochastic steps take explicit seeds; multi-seed
   runs quantify uncertainty, which itself is gated.
6. **Frontier models are advisory only** — they can propose review, never label, never
   self-certify, never satisfy a gate.

These invariants are encoded in code and asserted by tests. They are the part of the
product that is least negotiable and most valuable.
