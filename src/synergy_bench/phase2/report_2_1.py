"""Rebuild the Phase 2.1 tables and figures from the raw CSV rows (no training).

    python -m synergy_bench.phase2.report_2_1 [artifacts]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAMES = {
    "frozen_clip": "Frozen CLIP + MLP", "from_scratch": "From scratch",
    "from_scratch_gap": "From scratch (global pooling)",
    "vl_matched": "Position", "vl_color": "Colour (simple)", "vl_orientation": "Orientation (fine)",
}
COLORS = {"frozen_clip": "#0072B2", "from_scratch": "#D55E00", "linear": "#56B4E9", "mlp": "#0072B2"}


def summarize(rows: pd.DataFrame, keys: list[str], values: list[str]) -> pd.DataFrame:
    table = rows.groupby(keys)[values].agg(["mean", "std"])
    table.columns = [f"{name}_{statistic}" for name, statistic in table.columns]
    table["n_seeds"] = rows.groupby(keys)["seed"].nunique()
    return table.reset_index()


def build(artifacts="artifacts", *, probes_only: bool = False) -> None:
    root = Path(artifacts)
    for name in ("tables", "figures"):
        (root / name).mkdir(parents=True, exist_ok=True)

    probes = pd.read_csv(root / "results" / "phase2_probes.csv")
    table = summarize(probes, ["condition", "modalities", "probe_target", "head"], ["metric_accuracy"])
    table.to_csv(root / "tables" / "phase2_probes.csv", index=False)
    shown = table[(table.modalities == "image") & (table.probe_target == "attribute")]
    conditions = [name for name in ("vl_matched", "vl_color", "vl_orientation") if name in set(shown.condition)]
    figure, axis = plt.subplots(figsize=(4.8, 3))
    for shift, head in ((-0.18, "linear"), (0.18, "mlp")):
        part = shown[shown["head"] == head].set_index("condition").loc[conditions]
        axis.bar([x + shift for x in range(len(part))], part.metric_accuracy_mean, 0.34,
                 yerr=part.metric_accuracy_std, capsize=3, color=COLORS[head], label=f"{head} probe")
    axis.axhline(0.5, color="grey", linestyle=":", label="Chance")
    axis.set(xticks=range(len(conditions)), xticklabels=[NAMES[name] for name in conditions],
             ylabel="Test accuracy", ylim=(0.4, 1.02))
    axis.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3)
    _save(figure, root / "figures" / "phase2_probes")

    if probes_only:
        return

    rows = pd.read_csv(root / "results" / "phase2_sample_efficiency.csv")
    values = ["metric_accuracy", "metric_image_missing_accuracy", "metric_text_missing_accuracy",
              "trainable_parameters", "total_parameters", "time_training_seconds",
              "time_extraction_seconds"]
    table = summarize(rows, ["family", "fraction", "n_train"], values)
    table.to_csv(root / "tables" / "phase2_sample_efficiency.csv", index=False)
    figure, axis = plt.subplots(figsize=(4.8, 3))
    for family in ("frozen_clip", "from_scratch"):
        part = table[table.family == family]
        axis.errorbar(part.n_train, part.metric_accuracy_mean, yerr=part.metric_accuracy_std,
                      marker="o", capsize=3, color=COLORS[family], label=NAMES[family])
    axis.axhline(rows.metric_oracle.iloc[0], color="black", linestyle="--", label="Oracle")
    axis.axhline(0.5, color="grey", linestyle=":", label="Chance")
    sizes = sorted(table.n_train.unique())
    axis.set(xscale="log", xlabel="Training samples", ylabel="Test accuracy", ylim=(0.4, 1.0))
    axis.set_xticks(sizes, [str(size) for size in sizes])
    axis.minorticks_off()
    axis.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=2)
    _save(figure, root / "figures" / "phase2_sample_efficiency")


def _save(figure, stem: Path) -> None:
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", metadata={"CreationDate": None})
    figure.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Report Phase 2.1 experiments")
    parser.add_argument("artifacts", nargs="?", default="artifacts")
    parser.add_argument("--probes-only", action="store_true")
    args = parser.parse_args()
    build(args.artifacts, probes_only=args.probes_only)
