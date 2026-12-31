#!/bin/sh
# Phase 2.1: probes, H2 curves, tables and figures. Finished runs are skipped.
set -eu
export PYTHONPATH=src
python -m synergy_bench.phase2.representation configs/phase2/representation.yaml
python -m synergy_bench.phase2.sample_efficiency configs/phase2/sample_efficiency.yaml
python -m synergy_bench.phase2.report_2_1
