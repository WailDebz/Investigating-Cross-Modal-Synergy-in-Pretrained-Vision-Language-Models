import json

import pytest

from synergy_bench.phase2.final_reporting import build


def test_h3_report_requires_matched_seeds_and_ids(tmp_path):
    paths = []
    for condition in ("vl_color", "vl_orientation"):
        path = tmp_path / f"{condition}.jsonl"
        rows = [
            {"condition": condition, "seed": seed, "family": family,
             "sample_manifest_hash": condition, "selected_ids_hash": "same",
             "metrics": {"accuracy": score, "text_aware_oracle_accuracy": 0.9}}
            for seed in (0, 1, 2)
            for family, score in (("frozen_clip", 0.6), ("adapted_clip", 0.7))
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        paths.append(path)
    output = build(*paths, tmp_path / "summary.csv", tmp_path / "figure.svg")
    assert len(output) == 2
    assert all(row["paired_gain_mean"] == pytest.approx(0.1) for row in output)
    assert (tmp_path / "figure.svg").is_file()
    rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
    rows[-1]["selected_ids_hash"] = "different"
    paths[0].write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="selected IDs"):
        build(*paths, tmp_path / "summary.csv", tmp_path / "figure.svg")
