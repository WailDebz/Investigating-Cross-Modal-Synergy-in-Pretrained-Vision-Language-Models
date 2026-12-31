# Phase 2.1 — Representation and sample efficiency

Owner: **Walid (Student A)**

Planned branch: `phase2/2.1-representation-sample-efficiency`

Companion plan: [Phase 2.2](phase-2.2-fusion-adaptation.md)

## Purpose and size

Answer whether the pretrained image and text embeddings retain the attributes needed for Scenario C, and test H2 on fixed, nested training subsets. Supply one controlled visual-difficulty condition for the joint H3 comparison. This is a focused university study, not a new benchmark or a search over many foundation models.

This branch has four work packages, two experimental deliverables, tests, and an analysis note. Phase 2.2 has the same number of work packages and comparable ownership. If adaptation compute dominates, the team reduces optional breadth before assigning another study to either student.

## Start gate and shared protocol

Start from the same accepted Phase 1 `main` commit as Phase 2.2, after the Phase 1 completion branch is merged. Record that commit and the pinned CLIP revision in both branches. Reuse Phase 1.1 sample IDs, manifests, train/validation/test splits, and the Phase 1.2 cache and result contracts. The primary study is `vl_matched` Scenario C; A or E is a small sanity comparison only where needed.

Use seeds `0, 1, 2` for reported comparisons, one predefined head and training budget per direct comparison, and the same locked test IDs at every training size. Use validation data for model selection. Keep raw per-seed rows, including failed or inapplicable runs, and build figures from those rows. Pilot on a small configuration before spending the full compute budget.

Do not treat a failed frozen model as proof that fusion is insufficient until the representation probes are checked. If an operand is absent from the embeddings, report H2 as unsupported or inconclusive under this benchmark rather than forcing a positive claim.

## File ownership

Walid owns Phase 2.1-specific code, tests, configs, and artifacts descriptions, for example:

```text
src/synergy_bench/phase2/representation.py
src/synergy_bench/phase2/sample_efficiency.py
tests/test_phase2_representation.py
tests/test_phase2_sample_efficiency.py
configs/phase2/representation.yaml
configs/phase2/sample_efficiency.yaml
docs/planning/phase-2.1-representation-sample-efficiency.md
```

If the approved visual condition requires changes to `src/synergy_bench/data/`, Walid owns those changes and their dataset tests. Preserve the existing `vl_matched` configs and semantics; add a named condition rather than silently changing the Phase 1 dataset. Student B does not edit these files while the branches are separate.

Shared root files, the final report, and common result schema changes wait for integration. Propose a contract change to Wail before implementing it on either branch. No generated images, weights, caches, or full result files go into Git.

## 2.1-A — Freeze the comparison and probe the embeddings

1. Record the Phase 1 base commit, CLIP checkpoint/revision, data config and manifest hashes, selected image/text attributes, probe targets, and expected chance baselines.
2. Extract frozen image and text embeddings once through the existing sample-aligned cache. Train simple linear and one nonlinear probe for each assigned latent attribute using training data only; select on validation, evaluate once on the test split.
3. Keep target-label prediction separate from attribute recoverability. Report image-only, text-only, and the joint latent oracle context without giving latent values to the fusion models.
4. Save per-seed probe metrics and a small figure/table derived from raw rows.

Acceptance: a shuffled cache is realigned by `sample_id` or rejected; probes never read test labels during fitting or selection; each operand has a named, interpretable result; all reported rows carry the same manifest hash and CLIP revision.

## 2.1-B — H2: nested sample-efficiency study

1. Predeclare a small set of training fractions, such as 10%, 25%, and 100%, using Phase 1.1's nested subset helper. Keep validation/test IDs fixed within each seed.
2. Compare the from-scratch and frozen CLIP families with the same two modalities and the same nonlinear fusion head. Use the same selection and stopping rule where the architectures allow it; report any unavoidable parameter-budget difference.
3. Run three seeds on the primary C task. Record per-seed accuracy, mean and standard deviation, parameter counts, training/extraction time, and the subset IDs or a stable subset hash.
4. Plot accuracy against training size from saved results. Interpret H2 only in light of package A's representation probes.

Acceptance: subsets are nested; no test-set regeneration occurs; the comparison uses matched samples and splits; a cached rerun reproduces the rows and figure without re-extracting embeddings.

## 2.1-C — Controlled visual-difficulty condition for H3

1. Propose one simple-versus-fine visual attribute contrast within the existing image-text task. Write down exactly which latent changes, which modality contains the target information, and what remains invariant.
2. Obtain Wail's agreement on the condition before training either family. Implement it as a new named condition/config, preserving Phase 1 results and IDs.
3. Test label balance, channel roles, shortcut absence, deterministic rendering, and the appropriate oracle. Run a small visual and memory pilot.
4. Provide a compact fixture and manifest/hash to Wail. Document any limitation that makes the condition inconclusive.

Acceptance: a model cannot read hidden metadata; the intended fine attribute is visible in the rendered image; captions and template properties do not leak the target; the condition is reproducible and usable by the same loader contract.

## 2.1-D — Hand-off and interpretation

1. Write a short methods/results note with probe outcomes, H2 curves, uncertainty across seeds, and the visual-condition definition.
2. Review Wail's H1/H3 result rows for matching IDs, splits, modality availability, and condition names after integration.
3. State supported, unsupported, or inconclusive findings without claiming a positive hypothesis from a single smoke run.

Acceptance: tests and the small reproduction command pass from a fresh checkout; tables and figures regenerate from saved raw rows; Wail can run H3 on the supplied condition without copying generator logic.

## Branch and merge workflow

```bash
git switch main
git pull --ff-only
git switch -c phase2/2.1-representation-sample-efficiency
```

Work independently against the frozen Phase 1 contract. Open a pull request after packages A–C and tests are reviewable. Merge Phase 2.1 first because its condition and fixture are inputs to H3; then Wail updates Phase 2.2 from `main`. Both students review the joined H1–H3 interpretation before final submission.
