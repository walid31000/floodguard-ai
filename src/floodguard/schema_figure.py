"""Draw reports/figures/schema.png from sql/schema.sql: every table with its
primary key and foreign key columns. Every foreign key names its parent
table; those inside one column of the figure are also drawn as solid lines.
Dashed lines show which tables each derived table is built from.
"""

import argparse
import sqlite3

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from floodguard.config import PROJECT_ROOT, load_config

# column, row of each table; columns run from raw files to model output
PLACE = {
    "sources": (0, 0), "stations": (0, 1), "raw_files": (0, 2),
    "raw_levels": (1, 0), "raw_weather": (1, 1), "raw_reanalysis": (1, 2), "dq_log": (1, 3),
    "clean_levels": (2, 0), "clean_weather": (2, 1), "clean_reanalysis": (2, 2),
    "hourly_inputs": (3, 0), "hourly_features": (3, 1), "model_runs": (3, 2), "forecasts": (3, 3),
}
# built by code from the tables on the left, joined on station and time
DERIVED = [
    ("raw_levels", "clean_levels"), ("raw_weather", "clean_weather"), ("raw_reanalysis", "clean_reanalysis"),
    ("clean_levels", "hourly_inputs"), ("clean_weather", "hourly_inputs"), ("clean_reanalysis", "hourly_inputs"),
    ("hourly_inputs", "hourly_features"), ("hourly_features", "model_runs"),
]

COL_W, COL_GAP, ROW_H, LINE = 1.9, 0.3, 1.0, 0.12


def tables(schema_sql):
    """{table: (columns, primary key columns, {fk column: parent table})} in schema order."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(schema_sql)
    names = [row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    found = {}
    for name in names:
        info = conn.execute(f"PRAGMA table_info({name})").fetchall()
        pk = [row[1] for row in sorted(info, key=lambda row: row[5]) if row[5]]
        fks = {row[3]: row[2] for row in conn.execute(f"PRAGMA foreign_key_list({name})")}
        found[name] = ([row[1] for row in info], pk, fks)
    conn.close()
    return found


def box_lines(columns, pk, fks):
    lines = [(f"{col}  PK" + (", FK" if col in fks else ""), True) for col in pk]
    lines = [(f"{text} > {fks[col]}" if col in fks else text, is_pk) for (text, is_pk), col in zip(lines, pk)]
    lines += [(f"{col}  FK > {fks[col]}", False) for col in fks if col not in pk]
    rest = len(columns) - len(lines)
    if rest:
        lines.append((f"+ {rest} other column{'s' if rest > 1 else ''}", False))
    return lines


def draw(schema_sql, target):
    found = tables(schema_sql)
    missing = set(found) ^ set(PLACE)
    if missing:
        raise ValueError(f"tables without a place in the figure: {sorted(missing)}")
    rows = max(row for _, row in PLACE.values()) + 1
    width = 4 * COL_W + 3 * COL_GAP
    fig, ax = plt.subplots(figsize=(width + 0.1, rows * ROW_H + 0.3))
    ax.set_xlim(-0.5, width + 0.05)
    ax.set_ylim(-0.3, rows * ROW_H)
    ax.axis("off")

    boxes, rows_at = {}, {}
    for name, (columns, pk, fks) in found.items():
        col, row = PLACE[name]
        lines = box_lines(columns, pk, fks)
        h = 0.2 + LINE * len(lines)
        x, top = col * (COL_W + COL_GAP), rows * ROW_H - row * ROW_H - 0.08
        ax.add_patch(Rectangle((x, top - h), COL_W, h, facecolor="white", edgecolor="black", linewidth=0.8, zorder=2))
        ax.add_patch(Rectangle((x, top - 0.18), COL_W, 0.18, facecolor="#e8eef7", edgecolor="black",
                               linewidth=0.8, zorder=2))
        ax.text(x + 0.06, top - 0.09, name, fontsize=7, fontweight="bold", va="center", family="serif", zorder=3)
        for i, (text, is_pk) in enumerate(lines):
            ax.text(x + 0.06, top - 0.26 - i * LINE, text, fontsize=5.8, va="center", family="monospace",
                    fontweight="bold" if is_pk else "normal", zorder=3)
        boxes[name] = (x, top - h, COL_W, h)
        rows_at[name] = {key: top - 0.26 - i * LINE for i, key in enumerate(pk + [c for c in fks if c not in pk])}
        rows_at[name][None] = top - 0.09

    def arrow(start, end, **style):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, linewidth=0.6, zorder=1,
                                     **style))

    for child, (_, _, fks) in found.items():
        for column, parent in fks.items():
            (cx, _, cw, _), (px, _, pw, _) = boxes[child], boxes[parent]
            if cx != px:
                continue
            start_y, end_y = rows_at[child][column], rows_at[parent][None]
            arrow((cx, start_y), (px, end_y), color="black", connectionstyle="arc3,rad=-0.3")
    for source, built in DERIVED:
        (sx, sy, sw, sh), (bx, by, bw, bh) = boxes[source], boxes[built]
        if sx == bx:
            arrow((sx + sw / 2, sy), (bx + bw / 2, by + bh), color="#666666", linestyle=(0, (3, 2)))
        else:
            arrow((sx + sw, rows_at[source][None]), (bx, rows_at[built][None]), color="#666666",
                  linestyle=(0, (3, 2)))
    ax.text(0, -0.2, "PK primary key, FK foreign key, > parent table.  Solid: foreign key within a column.  "
            "Dashed: table built by code from another.", fontsize=6, family="serif")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return target


def main():
    argparse.ArgumentParser(description="Draw reports/figures/schema.png from sql/schema.sql.").parse_args()
    config = load_config()
    schema_sql = (PROJECT_ROOT / config["paths"]["schema"]).read_text(encoding="utf-8")
    target = draw(schema_sql, PROJECT_ROOT / config["paths"]["reports_dir"] / "figures" / "schema.png")
    print(f"wrote {target.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
