"""Join the two H3 conditions into one report from saved raw rows."""

from __future__ import annotations

import argparse
import csv
from html import escape
from pathlib import Path
from statistics import mean, stdev

from .report import read_rows


def build(color_path: str | Path, orientation_path: str | Path,
          table_path: str | Path, figure_path: str | Path) -> list[dict]:
    output = []
    for condition, path in (("vl_color", color_path), ("vl_orientation", orientation_path)):
        rows = read_rows(path)
        if not rows or {row.get("condition") for row in rows} != {condition}:
            raise ValueError(f"H3 raw rows do not identify {condition}")
        by_family = {
            family: {row["seed"]: row for row in rows if row["family"] == family}
            for family in ("frozen_clip", "adapted_clip")
        }
        seeds = set(by_family["frozen_clip"])
        if seeds != set(by_family["adapted_clip"]) or len(seeds) < 3:
            raise ValueError("H3 needs matched frozen/adapted rows for at least three seeds")
        if len({row["sample_manifest_hash"] for row in rows}) != 1 or len(
            {row["selected_ids_hash"] for row in rows}
        ) != 1:
            raise ValueError("H3 arms must use the same manifest and selected IDs")
        frozen = [by_family["frozen_clip"][seed]["metrics"]["accuracy"] for seed in sorted(seeds)]
        adapted = [by_family["adapted_clip"][seed]["metrics"]["accuracy"] for seed in sorted(seeds)]
        paired = [right - left for left, right in zip(frozen, adapted)]
        output.append({
            "condition": condition, "n_seeds": len(seeds),
            "frozen_mean": mean(frozen), "frozen_std": stdev(frozen),
            "adapted_mean": mean(adapted), "adapted_std": stdev(adapted),
            "paired_gain_mean": mean(paired), "paired_gain_std": stdev(paired),
            "oracle_accuracy": rows[0]["metrics"]["text_aware_oracle_accuracy"],
        })
    table_path = Path(table_path)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    bars = []
    for index, row in enumerate(output):
        y = 55 + index * 110
        bars.append(f'<text x="20" y="{y}" font-size="16">{escape(row["condition"])}</text>')
        for offset, label, value, deviation, color in (
            (12, "Frozen", row["frozen_mean"], row["frozen_std"], "#4c78a8"),
            (48, "Adapted", row["adapted_mean"], row["adapted_std"], "#f58518"),
        ):
            width = 400 * value
            bars.append(f'<text x="20" y="{y + offset + 13}" font-size="13">{label}</text>')
            bars.append(f'<rect x="110" y="{y + offset}" width="{width:.1f}" height="20" fill="{color}"/>')
            bars.append(f'<text x="{118 + width:.1f}" y="{y + offset + 15}" font-size="12">'
                        f'{value:.3f} ± {deviation:.3f}</text>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="720" height="300">'
           '<text x="20" y="27" font-size="18">H3 test accuracy by visual condition</text>'
           + "".join(bars) + "</svg>")
    figure_path = Path(figure_path)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure_path.write_text(svg, encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Join H3 color and orientation results")
    parser.add_argument("--color", required=True)
    parser.add_argument("--orientation", required=True)
    parser.add_argument("--table", required=True)
    parser.add_argument("--figure", required=True)
    args = parser.parse_args(argv)
    build(args.color, args.orientation, args.table, args.figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
