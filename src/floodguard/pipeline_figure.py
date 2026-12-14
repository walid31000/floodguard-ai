"""Draw reports/figures/pipeline.png: the processing flow from the sources to
the reports and the dashboard, with the module and the tables at each stage.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from floodguard.config import PROJECT_ROOT, load_config

# (title, modules, tables or files); one box per row, top to bottom
BOXES = [
    ("Sources", "", "OPW waterlevel.ie 07005 Trim, 07009 Navan\nMet Éireann 1375 Dunsany\nOpen-Meteo ERA5, four grid cells"),
    ("Download", "download.py", "data/raw/, data/manifest.csv"),
    ("Raw tables", "ingest.py", "sources, stations, raw_files (provenance),\nraw_levels, raw_weather, raw_reanalysis"),
    ("Clean", "clean.py", "clean_levels, clean_weather, clean_reanalysis,\ndq_log"),
    ("Hourly grid", "clean.py", "hourly_inputs"),
    ("Features", "features.py", "hourly_features"),
    ("Models", "train_eval.py (E1), deep.py (E4)", "model_runs, forecasts"),
    ("Experiments", "ablation.py (E2), dropout.py (E3)\nuncertainty.py, error_analysis.py",
     "E2 and E3 runs; intervals in forecasts"),
    ("Outputs", "", "reports/*.md, reports/figures/\napp.py (read-only dashboard)"),
]
STORED = {"Raw tables", "Clean", "Hourly grid", "Features", "Models"}

WIDTH, GAP, LINE = 3.2, 0.2, 0.14


def height(module, tables):
    lines = 1 + (module.count("\n") + 1 if module else 0) + tables.count("\n") + 1
    return 0.12 + lines * LINE


def draw(target):
    heights = [height(module, tables) for _, module, tables in BOXES]
    total = sum(heights) + GAP * (len(BOXES) - 1)
    fig, ax = plt.subplots(figsize=(3.5, total + 0.25))
    ax.set_xlim(0, 3.5)
    ax.set_ylim(-0.2, total + 0.05)
    ax.axis("off")
    x, mid = (3.5 - WIDTH) / 2, 1.75
    top = total
    tops = []
    for (title, module, tables), h in zip(BOXES, heights):
        y = top - h
        tops.append((top, y))
        fill = "#e8eef7" if title in STORED else "white"
        ax.add_patch(Rectangle((x, y), WIDTH, h, facecolor=fill, edgecolor="black", linewidth=0.8))
        line = top - 0.06
        ax.text(x + 0.08, line, title, fontsize=7.5, fontweight="bold", va="top", family="serif")
        line -= LINE
        if module:
            ax.text(x + 0.08, line, module, fontsize=6.3, va="top", family="monospace", linespacing=1.25)
            line -= LINE * (module.count("\n") + 1)
        ax.text(x + 0.08, line, tables, fontsize=6.5, va="top", family="serif", linespacing=1.25)
        if top < total:
            ax.add_patch(FancyArrowPatch((mid, top + GAP), (mid, top), arrowstyle="-|>",
                                         mutation_scale=8, linewidth=0.8, color="black"))
        top = y - GAP
    # experiments read the stored forecasts and write their runs and intervals back
    (_, model_bottom), (exp_top, _) = tops[6], tops[7]
    ax.add_patch(FancyArrowPatch((x + WIDTH - 0.2, exp_top), (x + WIDTH - 0.2, model_bottom), arrowstyle="-|>",
                                 mutation_scale=8, linewidth=0.8, color="black"))
    ax.text(0.05, -0.15, "Shaded: tables in data/floodguard.db (SQLite)", fontsize=5.8, family="serif")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return target


def main():
    argparse.ArgumentParser(description="Draw reports/figures/pipeline.png.").parse_args()
    config = load_config()
    target = draw(PROJECT_ROOT / config["paths"]["reports_dir"] / "figures" / "pipeline.png")
    print(f"wrote {target.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
