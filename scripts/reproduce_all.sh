#!/bin/sh
# Rebuild every submitted research table and figure from one entry point.
set -eu

MODE=${1:-run}
case "$MODE" in
  run|report) ;;
  *) echo "usage: $0 [run|report]" >&2; exit 2 ;;
esac

export PYTHONPATH=src
export MPLCONFIGDIR=artifacts/.matplotlib
mkdir -p "$MPLCONFIGDIR"
if [ -x .venv/bin/python ]; then
  PATH="$PWD/.venv/bin:$PATH"
  export PATH
fi
ROOT=artifacts/phase2_2

if [ "$MODE" = run ]; then
  python3 -m pytest -q

  python3 -m synergy_bench.cli run \
    --config configs/phase1/course.yaml --artifacts artifacts \
    --results artifacts/results/raw.jsonl
  scripts/reproduce_phase2_1.sh

  python3 -m synergy_bench.phase2.cli fusion \
    --config configs/phase2/fusion-full.yaml --artifacts artifacts \
    --results "$ROOT/h1_full/raw.jsonl"
  python3 -m synergy_bench.phase2.cli adaptation \
    --config configs/phase2/adaptation-color.yaml --artifacts artifacts \
    --results "$ROOT/h3_color/raw.jsonl"
  python3 -m synergy_bench.phase2.cli adaptation \
    --config configs/phase2/adaptation-orientation.yaml --artifacts artifacts \
    --results "$ROOT/h3_orientation/raw.jsonl"
  python3 -m synergy_bench.phase2.scratch_fusions run \
    --config configs/phase2/scratch-fusions.yaml --artifacts artifacts \
    --results "$ROOT/scratch/raw.jsonl"
  python3 -m synergy_bench.phase2.zero_shot run \
    --config configs/phase2/zero-shot.yaml \
    --results "$ROOT/zero_shot/raw.jsonl"
fi

python3 -m synergy_bench.cli report \
  --results artifacts/results/raw.jsonl \
  --table artifacts/tables/summary.csv \
  --figure artifacts/figures/accuracy.svg
if python3 -m synergy_bench.phase2.published_h2 complete \
  --raw artifacts/results/phase2_sample_efficiency.csv; then
  python3 -m synergy_bench.phase2.report_2_1
else
  python3 -m synergy_bench.phase2.report_2_1 --probes-only
  python3 -m synergy_bench.phase2.published_h2 report \
    --source docs/data/phase2_1_h2_published.csv --artifacts artifacts
fi

for STUDY in h1_full h3_color h3_orientation scratch; do
  python3 -m synergy_bench.phase2.cli report \
    --results "$ROOT/$STUDY/raw.jsonl" \
    --table "$ROOT/$STUDY/summary.csv" \
    --figure "$ROOT/$STUDY/accuracy.svg"
done
python3 -m synergy_bench.phase2.zero_shot report \
  --results "$ROOT/zero_shot/raw.jsonl" \
  --table "$ROOT/zero_shot/summary.csv"
python3 -m synergy_bench.phase2.final_reporting \
  --color "$ROOT/h3_color/raw.jsonl" \
  --orientation "$ROOT/h3_orientation/raw.jsonl" \
  --table "$ROOT/h3_comparison.csv" \
  --figure "$ROOT/h3_comparison.svg"
