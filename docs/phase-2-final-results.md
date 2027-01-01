# Phase 2 measured results

This is the experiment record for the university project. It is not the final
paper. Both students should check the scientific interpretation before using it
in the report or oral presentation.

## Protocol and reproduction

Run `scripts/reproduce_all.sh` in the project environment to regenerate the
experiments, figures and tables. Run `scripts/reproduce_all.sh report` to rebuild
those figures and tables from raw rows. Generated files live under `artifacts/`
and are ignored by Git. The CLIP model is ViT-B/32 at revision
`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. Each reported comparison
uses three model seeds, a fixed split, validation selection and a final test
evaluation. Standard deviations here describe variation across model seeds on
one synthetic test split. They do not measure variation across datasets.

The main C fusion study uses 3,000 training, 1,000 validation and 1,000 test
examples. Colour and orientation change only which image attribute carries the
image bit, while preserving labels, captions and split IDs. Frozen CLIP features
are aligned by sample ID and standardized with statistics from the selected
training rows. The from-scratch fusion comparison uses 1,000/500/500 samples.
The recorded machine is macOS 15.5 on arm64 with PyTorch 2.15.0 and no CUDA;
the 5,000-example C frozen-feature extraction took 78.6 seconds in its recorded
run. That extraction is shared by the H1 heads.

## H1: can a fusion head recover XOR from frozen CLIP features?

| Head | Test accuracy, mean ± SD | Trainable parameters | Mean head training time |
|---|---:|---:|---:|
| Image-only linear | 0.516 ± 0.008 | 513 | 0.09 s |
| Text-only linear | 0.510 ± 0.017 | 513 | 0.11 s |
| Linear concatenation | 0.528 ± 0.006 | 1,025 | 0.15 s |
| Late decision fusion | 0.520 ± 0.007 | 1,030 | 0.18 s |
| MLP fusion | 0.829 ± 0.011 | 65,665 | 0.56 s |
| Projected bilinear | 0.856 ± 0.005 | 16,706 | 0.34 s |

The text-aware oracle reaches 0.916. Both nonlinear heads exceed the late and
linear heads across all three seeds. Image-only and text-only label accuracy
remains near chance; the attribute probes in Phase 2.1 show that the separate
operands remain readable. Thus the measured pattern supports H1 for this
synthetic C task and this CLIP checkpoint. With either modality masked, the
nonlinear heads fall near chance, as the XOR construction predicts. Extraction
is shared across heads and must not be added to each head's training time.
Late fusion fits unimodal components and calibration on disjoint portions of
the training split, so each component sees fewer examples than a direct head.
That difference belongs in any interpretation of the head comparison.

## H2: does frozen CLIP win with fewer labels?

Phase 2.1 used equal training-update budgets at each data size and selected
learning rate and epoch on validation loss. Walid's committed methods note
records these rounded three-seed aggregates:

| Training samples | Frozen CLIP + MLP | From scratch |
|---:|---:|---:|
| 150 | 0.515 ± 0.036 | 0.914 ± 0.004 |
| 300 | 0.518 ± 0.012 | 0.914 ± 0.008 |
| 750 | 0.718 ± 0.033 | 0.915 ± 0.002 |
| 3,000 | 0.830 ± 0.007 | 0.915 ± 0.002 |

This contradicts the predicted low-data advantage on Scenario C. The from-scratch
model's 4 × 4 image grid preserves the position cue, while the frozen MLP needs
more examples to learn the interaction. The same 1,000 labelled validation
examples select every model, including those trained on only 150 labels.
The original raw per-seed H2 CSV was not committed. The tracked
`docs/data/phase2_1_h2_published.csv` transcribes the published aggregates and
the report command replots them when the raw CSV is incomplete. A full
`scripts/reproduce_all.sh` run regenerates the per-seed rows, including costs,
before replacing that aggregate-only figure.

## Scratch fusion and zero-shot controls

| Scratch fusion, 1,000/500/500 C split | Test accuracy, mean ± SD |
|---|---:|
| Early | 0.681 ± 0.206 |
| Intermediate | 0.917 ± 0.003 |
| Late | 0.532 ± 0.000 |

The intermediate model reaches the 0.914 oracle level within this sample's
variation. Early fusion is unstable across seeds (0.916, 0.532, 0.596), so its
mean alone is misleading. Late fusion stays at the majority-class baseline.
The scratch study uses a smaller fixed test set than H1; scores across these
two tables should not be treated as paired differences.

Fixed-prompt zero-shot CLIP was run only on A and E, the two scenarios where
the label can be phrased without the hidden text operand. It scores
0.501 ± 0.002 on each scenario across three dataset seeds, versus a sampled
oracle of 0.821. The predeclared prompts are “a blob on the left” and “a blob
on the right”. This is a negative baseline, not a tuned prompt search.

## H3: frozen versus final-block adaptation

| Visual condition | Frozen CLIP + MLP | Final-block adaptation + MLP | Paired adapted gain | Oracle |
|---|---:|---:|---:|---:|
| Colour | 0.914 ± 0.003 | 0.916 ± 0.000 | +0.002 ± 0.003 | 0.916 |
| Orientation (±1°) | 0.665 ± 0.018 | 0.487 ± 0.012 | −0.178 ± 0.030 | 0.916 |

Each condition uses 3,000/1,000/1,000 examples and three matched seeds. The
frozen head may train for up to 15 epochs at learning rate 0.001; adaptation
uses three epochs at learning rate 0.0001 on raw image/caption batches. Both
use validation-selected checkpoints and the same MLP head. The adapted arm
has 10,961,281 trainable parameters versus 65,665 in the frozen head. Its
per-seed training time was 238–324 seconds for colour and 225–318 seconds for
orientation. The frozen head took under one second per seed after shared
feature extraction. The adapted runs reached about 2.1–2.3 GB peak process
RSS in the recorded colour experiment; this is a process-wide high-water
mark, not isolated model memory.

The audit found nonzero gradients and changed values in all 34 approved
encoder parameter tensors for every seed, while the frozen encoder prefix
digest remained unchanged. Colour was already near the oracle with frozen
features, so adaptation had almost no room to improve. Orientation was harder:
the Phase 2.1 image-attribute probe reached 0.784 ± 0.009 with frozen
features, yet frozen XOR accuracy was only 0.665. Adaptation reduced XOR
accuracy to near chance. Its selected validation loss was 0.694–0.700 on
orientation, consistent with the test failure. **H3 is contradicted under
this predeclared three-epoch adaptation budget.** The experiment does not
identify whether different adaptation rates, more updates or another
checkpoint would change the result. Those options were not chosen using
this locked test result.

## Limits to discuss

- The benchmark is synthetic and uses one pretrained CLIP checkpoint.
- The H1 seed spread is conditional on a single data split.
- Frozen-feature extraction is shared, whereas adaptation processes raw images
  and captions during training; compare both accuracy and compute cost.
- The H3 arms have different epoch and learning-rate budgets. Their comparison
  measures the predeclared practical recipes, not equal training steps.
- The adapted head uses the initial frozen-feature training statistics. Changes
  to the encoder can shift that feature distribution; this was not isolated
  from the adaptation result.
- The scratch early-fusion result varies strongly by seed.
- The hidden test set has not been supplied in the repository.
