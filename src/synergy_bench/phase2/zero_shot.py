"""Predeclared zero-shot CLIP image baseline for text-expressible labels."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev

import torch
import yaml

from synergy_bench.data import build_dataset, load_split
from synergy_bench.data.config import load_data_config
from synergy_bench.evaluation.contracts import RunResult
from synergy_bench.experiment import _batches
from synergy_bench.models.contracts import summarize_parameters
from synergy_bench.models.foundation import FrozenCLIP

from .common import digest
from .report import write_rows


def run(config_path: str | Path, results_path: str | Path, *, clip_factory=None) -> list[dict]:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if set(config) != {"version", "clip", "seeds", "batch_size", "test_limit", "applicability", "data"}:
        raise ValueError("zero-shot config has missing or extra fields")
    if config["version"] != 1 or set(config["data"]) != {"A", "E"}:
        raise ValueError("zero-shot version 1 requires scenarios A and E")
    applicability = json.loads(
        (config_path.parent / config["applicability"]).read_text(encoding="utf-8")
    )
    if any(not applicability[scenario]["applicable"] for scenario in config["data"]):
        raise ValueError("zero-shot scenarios must be predeclared applicable")
    factory = clip_factory or (
        lambda checkpoint, revision: FrozenCLIP.from_pretrained(revision, checkpoint)
    )
    encoder = factory(config["clip"]["checkpoint"], config["clip"]["revision"])
    if (encoder.model_id, encoder.revision) != (
        config["clip"]["checkpoint"], config["clip"]["revision"]
    ):
        raise ValueError("zero-shot encoder identity mismatch")
    encoder.eval()
    counts = summarize_parameters(encoder)
    rows = []
    for scenario, relative_path in config["data"].items():
        base = load_data_config(config_path.parent / relative_path)
        if base.scenario != scenario:
            raise ValueError("zero-shot data scenario mismatch")
        prompts = applicability[scenario]["class_prompts"]
        if len(prompts) != 2 or any(not isinstance(prompt, str) or not prompt for prompt in prompts):
            raise ValueError("zero-shot requires two fixed class prompts")
        for seed in config["seeds"]:
            data_config = replace(base, data_seed=seed, split_seed=seed)
            bundle = build_dataset(data_config)
            batches = _batches(
                load_split(bundle, "test"), config["batch_size"], config["test_limit"]
            )
            if len(batches.sample_ids) != config["test_limit"]:
                raise ValueError("zero-shot test limit exceeds split size")
            predictions, targets = [], []
            started = time.perf_counter()
            with torch.inference_mode():
                for batch in batches:
                    scores = encoder.zero_shot_image_logits(batch.modalities["image"], prompts)
                    predictions.append(scores.argmax(1).cpu())
                    targets.append(batch.targets.cpu())
            elapsed = time.perf_counter() - started
            correct = torch.cat(predictions).eq(torch.cat(targets))
            target_by_id = dict(zip(bundle.manifest.sample_id, bundle.manifest.target))
            oracle_by_id = dict(zip(bundle.latents.sample_id, bundle.latents.oracle_pred))
            oracle = sum(
                oracle_by_id[sample_id] == target_by_id[sample_id]
                for sample_id in batches.sample_ids
            ) / len(batches.sample_ids)
            result = RunResult(
                config_hash=digest({"config": config, "scenario": scenario}),
                sample_manifest_hash=bundle.metadata["manifest_hash"],
                seed=seed, family="zero_shot_clip", modalities=("image",),
                head="fixed_prompts", metrics={"accuracy": float(correct.float().mean()),
                                                "text_aware_oracle_accuracy": float(oracle)},
                total_parameters=counts.total, trainable_parameters=counts.trainable,
                timings_seconds={"extraction_and_inference": elapsed}, status="completed",
            )
            rows.append({**asdict(result), "study": "zero_shot", "condition": "vl_matched",
                         "scenario": scenario,
                         "checkpoint": encoder.model_id, "revision": encoder.revision,
                         "class_prompts": prompts, "n_test": len(batches.sample_ids),
                         "selected_ids_hash": digest(batches.sample_ids),
                         "preprocessing_policy": "float01:no-rescale:normalized"})
    write_rows(results_path, rows)
    return rows


def report(results_path: str | Path, table_path: str | Path) -> None:
    with Path(results_path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError("zero-shot results are empty")
    lines = ["scenario,n_seeds,accuracy_mean,accuracy_std,oracle_mean"]
    for scenario in ("A", "E"):
        part = [row for row in rows if row["scenario"] == scenario]
        values = [row["metrics"]["accuracy"] for row in part]
        lines.append(
            f"{scenario},{len(part)},{mean(values):.6f},{stdev(values) if len(values) > 1 else 0:.6f},"
            f"{mean(row['metrics']['text_aware_oracle_accuracy'] for row in part):.6f}"
        )
    table_path = Path(table_path)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-shot CLIP baseline")
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run")
    run_cmd.add_argument("--config", required=True)
    run_cmd.add_argument("--results", required=True)
    report_cmd = commands.add_parser("report")
    report_cmd.add_argument("--results", required=True)
    report_cmd.add_argument("--table", required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.config, args.results)
    else:
        report(args.results, args.table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
