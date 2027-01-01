#!/bin/sh
set -eu

MODE=${1:-course}
case "$MODE" in
  smoke|course|report) ;;
  *) echo "usage: $0 [smoke|course|report]" >&2; exit 2 ;;
esac

ROOT=artifacts/phase2_2
if [ "$MODE" != report ]; then
  PYTHONPATH=src python3 -m pytest -q tests/test_phase2_fusion.py tests/test_phase2_adaptation.py
  PYTHONPATH=src python3 -m synergy_bench.phase2.cli fusion \
    --config "configs/phase2/fusion-$MODE.yaml" --artifacts "$ROOT" \
    --results "$ROOT/h1/raw.jsonl"
  PYTHONPATH=src python3 -m synergy_bench.phase2.cli adaptation \
    --config "configs/phase2/adaptation-$MODE.yaml" --artifacts "$ROOT" \
    --results "$ROOT/h3/raw.jsonl"
fi
for STUDY in h1 h3; do
  PYTHONPATH=src python3 -m synergy_bench.phase2.cli report \
    --results "$ROOT/$STUDY/raw.jsonl" \
    --table "$ROOT/$STUDY/summary.csv" \
    --figure "$ROOT/$STUDY/accuracy.svg"
done
