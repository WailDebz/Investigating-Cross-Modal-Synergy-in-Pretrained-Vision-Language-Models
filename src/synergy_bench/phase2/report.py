"""Persist Phase 2.2 raw rows and rebuild compact reports without training."""

from __future__ import annotations

import csv
import json
import platform
import resource
from dataclasses import asdict
from html import escape
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Mapping, Sequence

from synergy_bench.evaluation.contracts import RunResult
from synergy_bench.evaluation.core import runtime_metadata

from .common import BASE_COMMIT, PREPROCESSING_POLICY, StudyInputs, digest


def _peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def record(inputs: StudyInputs, result: RunResult, audit: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        **asdict(result),
        "study": inputs.config["study"],
        "condition": inputs.condition,
        "scenario": inputs.scenario,
        "checkpoint": inputs.config["clip"]["checkpoint"],
        "revision": inputs.config["clip"]["revision"],
        "preprocessing_policy": PREPROCESSING_POLICY,
        "selected_ids_hash": digest(inputs.selected_ids),
        "phase1_base_commit": BASE_COMMIT,
        "runtime": runtime_metadata(),
        "process_peak_rss_bytes": _peak_rss_bytes(),
        "audit": dict(audit or {}),
    }


def write_rows(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[float]] = {}
    for row in rows:
        if row["status"] != "completed":
            continue
        for metric, value in row["metrics"].items():
            if metric in {"cache_hit", "best_validation_loss"}:
                continue
            key = (
                row["study"], row.get("condition", "vl_matched"), row["scenario"],
                row["config_hash"], row["family"],
                "+".join(row["modalities"]), row["head"], metric,
            )
            groups.setdefault(key, []).append(float(value))
    output = []
    for key, values in sorted(groups.items()):
        study, condition, scenario, config_hash, family, modalities, head, metric = key
        output.append({
            "study": study, "condition": condition, "scenario": scenario,
            "config_hash": config_hash,
            "family": family, "modalities": modalities, "head": head, "metric": metric,
            "mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0,
            "n": len(values),
        })
    return output


def build_report(raw_path: str | Path, table_path: str | Path, figure_path: str | Path) -> None:
    rows = summarize(read_rows(raw_path))
    if not rows:
        raise ValueError("no completed Phase 2.2 result rows")
    table_path = Path(table_path)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    accuracy = [row for row in rows if row["metric"] == "accuracy"]
    width, line_height = 760, 28
    height = 50 + line_height * len(accuracy)
    bars = []
    for index, row in enumerate(accuracy):
        y = 35 + index * line_height
        label = f"{row['condition']} {row['family']} {row['head']} {row['modalities']}"
        bar_width = 330 * float(row["mean"])
        bars.append(f'<text x="8" y="{y + 13}" font-size="11">{escape(label)}</text>')
        bars.append(f'<rect x="385" y="{y}" width="{bar_width:.1f}" height="16" fill="#4c78a8"/>')
        bars.append(f'<text x="{390 + bar_width:.1f}" y="{y + 13}" font-size="11">'
                    f'{float(row["mean"]):.3f} ± {float(row["std"]):.3f}</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
           '<text x="8" y="21" font-size="15">Phase 2.2 test accuracy, mean ± SD</text>'
           + "".join(bars) + "</svg>")
    figure_path = Path(figure_path)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure_path.write_text(svg, encoding="utf-8")
