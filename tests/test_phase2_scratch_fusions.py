from pathlib import Path

from synergy_bench.phase2.report import build_report
from synergy_bench.phase2.scratch_fusions import run


def test_scratch_early_intermediate_late_run_on_same_samples(tmp_path: Path):
    root = Path(__file__).parents[1]
    rows = run(root / "configs" / "phase2" / "scratch-fusions-smoke.yaml",
               tmp_path / "artifacts", tmp_path / "scratch.jsonl")
    assert [row["head"] for row in rows] == ["early", "intermediate", "late"]
    assert len({row["sample_manifest_hash"] for row in rows}) == 1
    assert len({row["selected_ids_hash"] for row in rows}) == 1
    assert all("image_missing_accuracy" in row["metrics"] for row in rows)
    assert all(row["trainable_parameters"] > 0 for row in rows)
    late = rows[-1]["audit"]
    groups = [set(values) for values in late.values()]
    assert len(set.union(*groups)) == 32
    assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i + 1, 3))
    build_report(tmp_path / "scratch.jsonl", tmp_path / "summary.csv", tmp_path / "accuracy.svg")
    assert (tmp_path / "summary.csv").is_file()
