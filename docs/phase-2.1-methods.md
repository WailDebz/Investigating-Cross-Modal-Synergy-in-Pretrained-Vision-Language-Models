# Phase 2.1 - Methods and measured results

Base commit: `f4dc7a2`. CLIP ViT-B/32, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.
Data: Scenario C, 5,000 samples (3,000 / 1,000 / 1,000), seeds 0, 1, 2. The data and the split
are fixed; seeds change the training subset, the initialization and the batch order.

## Reproduce

```bash
python -m pip install -e ".[dev,legacy]"
python -m synergy_bench.phase2.representation configs/phase2/representation.yaml
python -m synergy_bench.phase2.sample_efficiency configs/phase2/sample_efficiency.yaml
python -m synergy_bench.phase2.report_2_1
```

`scripts/reproduce_phase2_1.sh` runs the three steps. Finished runs are skipped. Outputs go to
`artifacts/results`, `artifacts/tables` and `artifacts/figures`.

## Protocol

- Every model gets the same budget: two learning rates, 15 epochs of 94 updates, batch size 32,
  whatever the training size. Validation loss selects the learning rate and the epoch; the test
  split is used once per selected model.
- CLIP embeddings are standardized per dimension with training-subset statistics. They vary by
  about 0.005 per dimension, and an MLP on the raw concatenation stayed at chance on validation.
- `from_scratch` replaces the global average pooling of the Phase 1 image encoder by a 4 x 4
  grid. `from_scratch_gap` is the unchanged Phase 1 encoder, reported as an ablation.
- Probes predict `attribute` (what the modality shows) and `label` (the XOR target, a control).

## Visual conditions for H3

`vl_color` and `vl_orientation` share latents, captions, targets, splits and oracle with
`vl_matched` C. Each image is a grating with a colour (red/green) and a tilt (-1/+1 degree). Only
the attribute that carries the image bit changes, so both conditions have the same image
distribution. The tilt was chosen on train/validation images: a linear CLIP probe trained on 800
images reached 0.80 at 1 degree, 0.96 at 2 degrees and 1.00 at 5 and 10 degrees.

Use them in any Phase 1 or Phase 2 config with `configs/phase2/data/vl_color_C.yaml` and
`configs/phase2/data/vl_orientation_C.yaml`.

| Condition | Manifest hash (first 16 characters) |
|---|---|
| `vl_matched` | `0a075a1fcb0d905f` |
| `vl_color` | `7d6b5353047b860c` |
| `vl_orientation` | `69aa442f539510b4` |

## Results (test accuracy, mean +/- standard deviation over 3 seeds)

Attribute probes on the image embedding:

| Attribute | Linear | MLP |
|---|---|---|
| Position (`vl_matched`) | 0.908 +/- 0.002 | 0.925 +/- 0.003 |
| Colour (`vl_color`) | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| Orientation (`vl_orientation`) | 0.784 +/- 0.009 | 0.821 +/- 0.012 |

The caption category is read perfectly (1.000) and all label probes lie between 0.494 and 0.518.

Sample efficiency on Scenario C (oracle 0.916):

| Training samples | Frozen CLIP + MLP | From scratch |
|---|---|---|
| 150 | 0.515 +/- 0.036 | 0.914 +/- 0.004 |
| 300 | 0.518 +/- 0.012 | 0.914 +/- 0.008 |
| 750 | 0.718 +/- 0.033 | 0.915 +/- 0.002 |
| 3,000 | 0.830 +/- 0.007 | 0.915 +/- 0.002 |

`from_scratch_gap` reaches 0.488 +/- 0.013 with 3,000 samples. With the image or the caption removed at test
time, all models fall to between 0.469 and 0.507.

## Limits

- Model selection uses 1,000 labelled validation samples at every training size.
- The 4 x 4 grid and the standardization were chosen on Scenario C validation data.
- Images are simple and synthetic, far from the CLIP training images; one foundation model only.
- At 3,000 samples the training subset is the same for all seeds.
