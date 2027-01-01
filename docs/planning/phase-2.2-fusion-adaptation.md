# Phase 2.2 — Fusion and adaptation experiments

Current status: Phase 2.1 has merged into `main`. The larger H1 study and the
visual-condition H3 studies use its common data and frozen-feature contracts. See
[the final results note](../phase-2-final-results.md) for the integrated outcomes;
[the Phase 2.2 pilot note](phase-2.2-results.md) remains as a record of the initial
small run.

Owner: **Wail DEBZ (Student B)**

Planned branch: `phase2/2.2-fusion-adaptation`

Companion plan: [Phase 2.1](phase-2.1-representation-sample-efficiency.md)

## Purpose and size

Test H1 with matched frozen embeddings and fusion heads, then test H3 by comparing frozen and lightweight-adapted CLIP on the primary task and Walid's controlled visual condition. This branch has four work packages, two experimental deliverables, tests, and an analysis note, matching the density of Phase 2.1. Keep the matrix small enough for university compute and reporting time.

## Start gate and shared protocol

Start from the same accepted Phase 1 `main` commit as Phase 2.1, after the Phase 1 completion branch is merged. Record the base commit and pinned CLIP revision. Reuse the common loader, sample IDs, manifests, frozen embedding cache, and result format. Use three reported seeds (`0, 1, 2`), fixed validation/test IDs within each seed, validation-only checkpoint selection, and a single final test evaluation per selected configuration.

The primary task is `vl_matched` C. A small A or E sanity run can help interpret C, but an exhaustive scenario-by-head grid is outside this university-project scope. First estimate runtime on the smoke setting; if the full adaptation run exceeds the available CPU/free-tier GPU budget, reduce optional heads or sanity runs and document the limitation. Do not remove the required seed uncertainty from reported comparisons without explicitly marking the result exploratory.

## File ownership

Wail owns Phase 2.2-specific code, tests, configs, and artifacts descriptions, for example:

```text
src/synergy_bench/phase2/fusion_study.py
src/synergy_bench/phase2/adaptation_study.py
tests/test_phase2_fusion.py
tests/test_phase2_adaptation.py
configs/phase2/fusion.yaml
configs/phase2/adaptation.yaml
docs/planning/phase-2.2-fusion-adaptation.md
```

Wail owns necessary model/evaluation changes on this branch. Walid owns dataset changes and representation/sample-efficiency modules on Phase 2.1. Neither student edits the other's Phase 2 files. Changes to shared result contracts, root README, the final report, or a common command are reviewed during integration. Generated weights, embedding caches, image data, and full result files stay outside Git.

While Walid's new visual condition is being developed, use the existing Scenario C contract fixture. Do not duplicate its generator or predict the final condition's labels from metadata. After Phase 2.1 merges, update this branch from `main` and use the real condition/manifest.

## 2.2-A — Freeze H1 comparison choices

1. Predeclare the image-text C task, frozen CLIP revision, the same embedding rows, training budget, projection dimensions, and fusion heads: linear concatenation, one-hidden-layer MLP, projected bilinear, and decision-level late fusion.
2. Verify that late-fusion component classifiers and calibration use training/out-of-fold or designated meta-training predictions. Reserve validation for selection and test for final evaluation.
3. Add a small integration test for modality masks, embedding alignment, bilinear dimensions, and test-label isolation.

Acceptance: every direct head comparison has identical sample IDs, modality availability, and frozen encoder features; late-fusion calibration does not train on the test set or consume the only validation set as meta-training.

## 2.2-B — H1: fusion strategy study

1. Run the four predeclared heads on C for three seeds. Include image-only and text-only baselines, plus a small redundancy sanity check if useful.
2. Keep raw per-seed metrics, mean and standard deviation, trainable/total parameter counts, extraction/training/inference time, and hardware/software information.
3. Build one comparison table and figure from raw rows. Use Walid's probes to distinguish a missing operand in an embedding from a fusion-head failure.
4. State whether H1 is supported, contradicted, or inconclusive within this dataset and compute budget.

Acceptance: the result table can be regenerated without model training; each raw row identifies its head, seed, manifest hash, checkpoint, and preprocessing policy; conclusions do not rely on one seed.

## 2.2-C — H3: frozen versus lightweight adaptation

1. Compare frozen CLIP plus the selected nonlinear head against final-block/projection adaptation plus the same head and data protocol. Reuse cached final embeddings only for the frozen arm.
2. Run the primary C condition first. Once Phase 2.1 merges, repeat the small predeclared comparison on Walid's simple-versus-fine condition using its exact manifest.
3. Audit trainable parameter names, gradients, at least one changed approved encoder weight, and unchanged frozen-prefix weights. Record runtime and peak memory.
4. If adaptation is infeasible on the available hardware, document the measured limit and a smaller still-comparable pilot; do not silently substitute head-only training for encoder adaptation.

Acceptance: both arms use matched IDs and splits; adapted training consumes raw image/text batches; the fine-condition result is interpreted against Walid's representation probes and oracle/shortcut checks.

## 2.2-D — Reproduction, review, and interpretation

1. Provide a compact command for the H1/H3 matrix and a report-from-raw-results command. Keep the data and model configuration snapshots with hashes.
2. Write a short methods/results note, including uncertainty, negative results, compute limits, and distinctions between representation and fusion failures.
3. Review Phase 2.1's probe and H2 outputs for the common experimental contract. Jointly reconcile H1–H3 findings and prepare the final university deliverables against the professor's actual submission instructions.

Acceptance: tests and a clean-checkout smoke run pass; raw rows reproduce all Phase 2.2 figures/tables; both students approve the interpretation and document contributions.

## Branch and merge workflow

```bash
git switch main
git pull --ff-only
git switch -c phase2/2.2-fusion-adaptation
```

Develop H1 and the primary C adaptation comparison in parallel with Phase 2.1. Open a pull request for review. After Walid's Phase 2.1 branch merges, bring updated `main` into this branch, run H3 on the approved visual condition, verify the joined results, and then merge Phase 2.2. The final report is a joint integration task, not a third branch's independent experiment.
