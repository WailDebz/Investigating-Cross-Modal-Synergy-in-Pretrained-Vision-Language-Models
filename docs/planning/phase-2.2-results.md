# Phase 2.2 methods and results: Scenario C

Status: primary C study run; visual-difficulty follow-up awaits the Phase 2.1 condition.

## Reproduce

Start from Phase 1 `main` commit `f4dc7a2fdf922a9c81251be1ccf71347f99a8f62`.
Install the root project environment, then run:

```bash
scripts/reproduce_phase2_2.sh smoke
scripts/reproduce_phase2_2.sh course
scripts/reproduce_phase2_2.sh report
```

The `report` command reads raw JSONL only; it does not train models. Raw rows, exact
configuration and runtime snapshots, selected IDs, summaries, and SVG figures are
under `artifacts/phase2_2/` and are intentionally ignored by Git. Both studies use
the pinned `openai/clip-vit-base-patch32` revision
`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, normalized frozen embeddings,
and the same Scenario C manifest and selected sample IDs. The manifest hash is
`0a075a1fcb0d905fd7b774194ec21643b01d49b1f2e40f32942e670a523521b0`;
the selected-ID hash is
`3ea360da971a8c48b23318a79b4aa33d28e513b825989af16f042488a227b027`.

The course selection uses 192 training, 64 validation, and 64 test samples from the
5,000-sample C manifest. Seeds 0, 1, and 2 change model initialization and training
order; the selected data are fixed. Validation chooses checkpoints; test labels are
used only for final metrics. Mean and standard deviation below describe model-seed
variation on that one test set, not population uncertainty.
A second course invocation reused the frozen cache and reproduced every metric and
adaptation audit; `cache_hit` distinguishes extraction from cache lookup in raw rows.

## H1: fusion strategy

Frozen CLIP image/text features are extracted once and joined by sample ID. Linear
concatenation, one-hidden-layer MLP, projected bilinear, and decision-level late
fusion use the same features and selected IDs. Image-only and text-only linear heads
are references. The first three heads train on all 192 training samples for at most
10 epochs. Late fusion uses a stratified 50/25/25 division of the training portion:
component fitting, component checkpointing, and separate calibration. The common
validation split selects the calibrator checkpoint; no test prediction enters fitting.
This necessary division means late fusion's component heads see fewer examples than
the other heads.

| Head | Test accuracy, mean ± SD (3 seeds) |
|---|---:|
| Linear concatenation | 0.526 ± 0.009 |
| MLP | 0.531 ± 0.056 |
| Projected bilinear | 0.557 ± 0.036 |
| Late fusion | 0.568 ± 0.018 |
| Image-only linear | 0.578 ± 0.000 |
| Text-only linear | 0.531 ± 0.054 |

The selected test set has 37 positive and 27 negative labels, so the majority-class
accuracy is 0.578. The text-aware oracle reaches 0.906. None of the fusion heads
shows convincing synergy over that simple reference. **H1 is inconclusive** here.
Walid's operand probes are needed before attributing the result to representation
loss or to a fusion head.

## H3: frozen versus final-block adaptation

Both arms use the same MLP head, selected IDs, 2-epoch limit, and validation rule.
The frozen arm reads cached final embeddings. The adapted arm reads raw images and
captions, updates the approved final vision/text transformer blocks and projections,
and never trains on cached final embeddings. Every seed's audit found gradients and
changed values in 34 approved encoder parameter tensors; a digest of every frozen
encoder parameter stayed unchanged.

| Family | Test accuracy, mean ± SD (3 seeds) | Mean training time |
|---|---:|---:|
| Frozen CLIP + MLP | 0.500 ± 0.078 | 0.01 s |
| Final-block-adapted CLIP + MLP | 0.578 ± 0.000 | 12.77 s |

The adapted score equals the 0.578 majority-class reference. **The primary C H3
comparison is inconclusive**; the paired difference does not establish that
adaptation recovered the needed visual attribute. The adapted run reached about
1.70 GB peak process RSS on the tested Mac; this is a process-wide high-water mark,
not an isolated model-memory measurement. The frozen feature extraction was shared
across heads and must not be summed per row.

## Pending joint input

The Phase 2.1 branch and its agreed simple-versus-fine visual condition have not
been published. Phase 2.2's adaptation runner accepts any compatible data config
through `--config`, so the small H3 comparison can be repeated after that condition
is merged, using its exact manifest. Walid's probe/H2 rows and both students' review
are also needed before a joint H1–H3 interpretation or final report claim.
