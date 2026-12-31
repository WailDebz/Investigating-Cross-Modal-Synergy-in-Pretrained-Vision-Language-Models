# Phase 1 university-project handoff

Status: completed for the bounded course scope on `phase1/finish-foundation`.

## What is ready

- The original TP1 files remain preserved under `legacy/tp1/` with regression tests.
- The deterministic `vl_matched` A-E data path, split manifests, text channel, rendering,
  and text-aware oracles are available to both students.
- The shared runner supports scratch, frozen CLIP, and final-block-adapted CLIP models,
  with common heads, validation-selected checkpoints, frozen embedding caches, and
  per-run parameter and timing fields.
- `scripts/reproduce_phase1.sh smoke` passed with the pinned real CLIP checkpoint.
- `scripts/reproduce_phase1.sh course` passed with three seeds. It produced 33 raw rows:
  the three families on multimodal C, scratch/frozen image-only and text-only C
  baselines, and scratch/frozen multimodal A/E sanity runs. Each multimodal result
  includes image-missing and text-missing test accuracy. The command also writes
  exact config and runtime snapshots, selected sample IDs, a text-aware oracle metric,
  aggregate CSV, and an SVG figure.
- The full test suite passed: 259 tests.

## How to reproduce

Follow the environment setup in the root README, then run:

```bash
scripts/reproduce_phase1.sh course
```

Generated outputs are local and ignored by Git. The first run downloads the pinned
CLIP checkpoint; later runs can use the cache. Use `smoke` for a faster engineering
check. `full` remains an optional, much larger configuration.

## Interpretation and next work

The course run selects only 32 training, 16 validation, and 16 test examples from each
5,000-sample scenario manifest. Its accuracy values are pipeline checks, not evidence
for or against synergy or CLIP's advantage. The original research-grade Phase 1 plan
proposed larger sample-efficiency and corruption curves, latent probes, zero-shot A/E
results, and historical notebook metric matching. Those analyses are not claimed here.
The Phase 2.1 and 2.2 plans describe the next two-student research work; the final
university report should interpret only experiments actually run at adequate scale.
