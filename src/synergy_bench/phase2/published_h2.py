"""Replot Walid's committed H2 aggregate when its raw per-seed CSV is absent."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def complete_raw(path: str | Path) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    rows = pd.read_csv(path)
    expected = {
        (family, fraction, seed)
        for seed in (0, 1, 2)
        for fraction in (0.05, 0.1, 0.25, 1.0)
        for family in (("frozen_clip", "from_scratch", "from_scratch_gap")
                       if fraction == 1.0 else ("frozen_clip", "from_scratch"))
    }
    actual = set(zip(rows.family, rows.fraction, rows.seed))
    return len(rows) == len(expected) and actual == expected and rows.config_hash.nunique() == 1


def report(source: str | Path, artifacts: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = Path(source)
    root = Path(artifacts)
    table_dir = root / "tables"
    figure_dir = root / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(source).sort_values("n_train")
    if list(rows.n_train) != [150, 300, 750, 3000]:
        raise ValueError("published H2 aggregate must contain the four declared training sizes")
    for column in ("frozen_mean", "frozen_std", "scratch_mean", "scratch_std", "oracle"):
        if rows[column].isna().any() or (rows[column] < 0).any() or (rows[column] > 1).any():
            raise ValueError(f"invalid published H2 value in {column}")
    rows.to_csv(table_dir / "phase2_sample_efficiency_published.csv", index=False)
    (table_dir / "phase2_sample_efficiency_published.source.txt").write_text(
        "Transcribed rounded three-seed aggregates from docs/phase-2.1-methods.md. "
        "Raw per-seed H2 rows were not available in this checkout.\n", encoding="utf-8"
    )
    figure, axis = plt.subplots(figsize=(5.2, 3.2))
    for prefix, label, colour in (
        ("frozen", "Frozen CLIP + MLP", "#0072B2"),
        ("scratch", "From scratch", "#D55E00"),
    ):
        axis.errorbar(rows.n_train, rows[f"{prefix}_mean"], yerr=rows[f"{prefix}_std"],
                      marker="o", capsize=3, color=colour, label=label)
    axis.axhline(rows.oracle.iloc[0], color="black", linestyle="--", label="Oracle")
    axis.set(xscale="log", xlabel="Training samples", ylabel="Test accuracy", ylim=(0.4, 1.0))
    axis.set_xticks(rows.n_train, [str(value) for value in rows.n_train])
    axis.minorticks_off()
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    figure.text(0.5, 0.01, "Published Phase 2.1 aggregate; three model seeds",
                ha="center", fontsize=8)
    stem = figure_dir / "phase2_sample_efficiency_published"
    figure.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=200)
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight",
                   metadata={"CreationDate": None})
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report committed H2 aggregate")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("complete")
    check.add_argument("--raw", required=True)
    plot = commands.add_parser("report")
    plot.add_argument("--source", required=True)
    plot.add_argument("--artifacts", required=True)
    args = parser.parse_args(argv)
    if args.command == "complete":
        return 0 if complete_raw(args.raw) else 1
    report(args.source, args.artifacts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
