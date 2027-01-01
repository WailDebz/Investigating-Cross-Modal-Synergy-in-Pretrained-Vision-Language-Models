import json
from pathlib import Path

import yaml

from phase2_helpers import fake_clip
from synergy_bench.phase2.zero_shot import report, run


def test_zero_shot_only_uses_predeclared_applicable_scenarios(tmp_path: Path):
    root = Path(__file__).parents[1]
    data = {}
    for scenario in ("A", "E"):
        values = yaml.safe_load((root / "configs" / "phase1" / "data" /
                                 f"vl_matched_{scenario}.yaml").read_text())
        values["n_samples"] = 40
        values["image"]["size"] = 16
        path = tmp_path / f"{scenario}.yaml"
        path.write_text(yaml.safe_dump(values))
        data[scenario] = path.name
    applicability = root / "configs" / "phase1" / "models" / "zero_shot_applicability.json"
    (tmp_path / "applicability.json").write_text(applicability.read_text())
    config = tmp_path / "zero-shot.yaml"
    config.write_text(yaml.safe_dump({
        "version": 1, "clip": {"checkpoint": "fake/clip",
                                "revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"},
        "seeds": [0, 1], "batch_size": 4, "test_limit": 4,
        "applicability": "applicability.json", "data": data,
    }))
    raw = tmp_path / "raw.jsonl"
    rows = run(config, raw, clip_factory=fake_clip)
    assert len(rows) == 4
    assert {row["scenario"] for row in rows} == {"A", "E"}
    assert all(row["trainable_parameters"] == 0 for row in rows)
    assert all(row["n_test"] == 4 and len(row["class_prompts"]) == 2 for row in rows)
    assert len({row["sample_manifest_hash"] for row in rows}) == 4
    assert len(raw.read_text().splitlines()) == 4
    table = tmp_path / "summary.csv"
    report(raw, table)
    assert len(table.read_text().splitlines()) == 3
    assert json.loads(raw.read_text().splitlines()[0])["study"] == "zero_shot"
