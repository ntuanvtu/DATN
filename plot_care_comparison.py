"""
Generate 5 horizontal bar chart images comparing CARE evaluation results across 3 methods.

Outputs (in --out_dir):
  plot1_coverage.png    — Coverage score
  plot2_accuracy.png    — Accuracy score
  plot3_earliness.png   — Earliness score
  plot4_reliability.png — Reliability score
  plot5_care_score.png  — Final CARE score

Each image is a standalone horizontal bar chart (one bar per method).
Methods: Autoencoder, Isolation Forest, Random baseline.

Usage:
  python plot_care_comparison.py
  python plot_care_comparison.py --out_dir figures/
"""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()

RESULTS_DIRS = {
    "Autoencoder":       BASE_DIR / "results2",
    "Isolation Forest":  BASE_DIR / "results_if",
    "Random":            BASE_DIR / "results_random",
    "All-Normal":        BASE_DIR / "result_all_false",
    "All-Anomaly":       BASE_DIR / "result_all_true",
}

# Teal colour matching the reference image
TEAL = "#2db892"

FIGSIZE = (7, 2.8)   # width × height (inches) per chart
DPI = 150


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_summaries() -> dict:
    """Return {method_label: pd.Series} for the fraction_min10pct row."""
    out = {}
    for label, rdir in RESULTS_DIRS.items():
        df = pd.read_csv(rdir / "care_score_summary.csv")
        out[label] = df[df["method"] == "fraction_min10pct"].iloc[0]
    return out


# ---------------------------------------------------------------------------
# Single horizontal bar chart
# ---------------------------------------------------------------------------

def make_hbar(title: str, values: dict, out_path: Path) -> None:
    """
    Horizontal bar chart for one CARE metric.

    Parameters
    ----------
    title  : chart title (also used as the metric name above the bars)
    values : {method_label: float}  — ordered dict
    out_path : where to save the PNG
    """
    labels = list(values.keys())
    scores = [values[l] for l in labels]

    fig, ax = plt.subplots(figsize=FIGSIZE)

    bars = ax.barh(labels, scores, color=TEAL, height=0.5, zorder=3)

    # White score label inside each bar (skip if bar is too short to fit)
    for bar, val in zip(bars, scores):
        bar_w = bar.get_width()
        if bar_w > 0.08:
            ax.text(
                bar_w / 2,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}",
                ha="center", va="center",
                color="white", fontsize=11, fontweight="bold",
            )
        elif bar_w > 0:
            # Very short bar — label just outside to the right
            ax.text(
                bar_w + 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}",
                ha="left", va="center",
                color="#333333", fontsize=9,
            )

    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="y", labelsize=10)
    ax.invert_yaxis()   # keep top-to-bottom order matching input dict

    # Minimal frame
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)   # hide y tick marks

    ax.set_title(title, fontsize=12, pad=8)
    ax.grid(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out_dir", type=Path, default=BASE_DIR / "figures",
                        help="Directory to save PNG outputs.\nDefault: figures/")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = load_summaries()

    # Extract per-metric values for each method (preserves insertion order)
    def vals(key):
        return {label: float(row[key]) for label, row in summaries.items()}

    # --- Plot 1: Coverage ---
    make_hbar(
        title="Coverage",
        values=vals("avg_coverage"),
        out_path=out_dir / "plot1_coverage.png",
    )

    # --- Plot 2: Accuracy ---
    make_hbar(
        title="Accuracy",
        values=vals("avg_accuracy"),
        out_path=out_dir / "plot2_accuracy.png",
    )

    # --- Plot 3: Earliness ---
    make_hbar(
        title="Earliness",
        values=vals("avg_earliness"),
        out_path=out_dir / "plot3_earliness.png",
    )

    # --- Plot 4: Reliability ---
    make_hbar(
        title="Reliability",
        values=vals("reliability"),
        out_path=out_dir / "plot4_reliability.png",
    )

    # --- Plot 5: Final CARE Score ---
    make_hbar(
        title="CARE Score",
        values=vals("care_score"),
        out_path=out_dir / "plot5_care_score.png",
    )


if __name__ == "__main__":
    main()
