"""
2×3 UMAP grid of raw FM embeddings (no isotropic regularisation).

Rows : by label  |  by user
Cols : Moment    |  HuBERT  |  Chronos

Usage:
    python scripts/plot_fm_umap.py --downsample 2 --out_dir plots
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

matplotlib.use("Agg")
import scienceplots          # noqa: F401
import umap

plt.style.use(["science", "no-latex"])

LABEL_NAMES  = {0: "Baseline", 1: "Amusement", 2: "Stress"}
LABEL_COLORS = ["#4C72B0", "#55A868", "#C44E52"]
USER_CMAP    = matplotlib.colormaps.get_cmap("tab20")

FMS = [
    ("Moment",  "embeddings/wesad_stress_moment.npz"),
    ("HuBERT",  "embeddings/wesad_stress_hubert.npz"),
    ("Chronos", "embeddings/wesad_stress_chronos.npz"),
]


def load_flat(path, downsample):
    d    = np.load(path, allow_pickle=True)
    emb  = d["embeddings"][::downsample]          # (N, C, D)
    flat = emb.reshape(len(emb), -1)              # (N, C*D)
    return flat, d["labels"][::downsample], d["users"][::downsample].astype(str)


def scatter_label(ax, proj, labels):
    for i, lbl in enumerate(np.unique(labels)):
        m = labels == lbl
        ax.scatter(proj[m, 0], proj[m, 1],
                   c=LABEL_COLORS[i], s=4, alpha=0.55,
                   linewidths=0, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ["top","right","bottom","left"]:
        ax.spines[sp].set_visible(False)


def scatter_user(ax, proj, users):
    unique = np.unique(users)
    for i, u in enumerate(unique):
        m = users == u
        ax.scatter(proj[m, 0], proj[m, 1],
                   c=[USER_CMAP(i / max(len(unique)-1, 1))],
                   s=4, alpha=0.55, linewidths=0, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ["top","right","bottom","left"]:
        ax.spines[sp].set_visible(False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--downsample", type=int, default=2)
    p.add_argument("--umap_neighbors", type=int, default=15)
    p.add_argument("--umap_min_dist",  type=float, default=0.1)
    p.add_argument("--out_dir", default="plots")
    args = p.parse_args()

    fig, axes = plt.subplots(2, 3, figsize=(13, 9))

    for col, (name, path) in enumerate(FMS):
        print(f"Loading {name}...")
        flat, labels, users = load_flat(path, args.downsample)
        print(f"  shape={flat.shape}, running UMAP (×2)...")

        reducer = umap.UMAP(n_neighbors=args.umap_neighbors,
                            min_dist=args.umap_min_dist,
                            random_state=42, verbose=False)

        # fit once, use for both rows
        proj = reducer.fit_transform(flat)

        axes[0, col].set_title(name, fontsize=24, fontweight="bold", pad=8)
        scatter_label(axes[0, col], proj, labels)
        scatter_user (axes[1, col], proj, users)

    # row labels
    axes[0, 0].set_ylabel("Label", fontsize=20, labelpad=8)
    axes[1, 0].set_ylabel("User",  fontsize=20, labelpad=8)

    # shared legend — labels row
    label_handles = [
        mpatches.Patch(color=LABEL_COLORS[i], label=LABEL_NAMES[i])
        for i in range(3)
    ]
    fig.legend(handles=label_handles, loc="lower left",
               bbox_to_anchor=(0.01, -0.05), ncol=3,
               fontsize=13, frameon=False)

    # shared legend — users row
    unique_users = sorted(np.unique(np.load(FMS[0][1], allow_pickle=True)["users"].astype(str)),
                          key=int)
    user_handles = [
        mpatches.Patch(color=USER_CMAP(i / max(len(unique_users)-1, 1)),
                       label=f"User {u}")
        for i, u in enumerate(unique_users)
    ]
    fig.legend(handles=user_handles, loc="lower right",
               bbox_to_anchor=(0.99, -0.05), ncol=5,
               fontsize=13, frameon=False)

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.subplots_adjust(hspace=0.25, wspace=0.15)

    Path(args.out_dir).mkdir(exist_ok=True)
    out = Path(args.out_dir) / f"fm_umap_ds{args.downsample}.pdf"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")

    # ── LaTeX ─────────────────────────────────────────────────────────────────
    ds  = args.downsample
    latex = (
        "% Requires \\usepackage{graphicx}\n"
        "\\begin{figure}[t]\n"
        "  \\centering\n"
        f"  \\includegraphics[width=\\linewidth]{{figures/fm_umap_ds{ds}.pdf}}\n"
        "  \\caption{%\n"
        f"    UMAP projections of raw foundation-model embeddings on WESAD (factor-{ds} downsample).\n"
        "    \\textbf{Top row}: coloured by stress label\n"
        "    (\\textcolor{blue}{baseline}, \\textcolor{green!60!black}{amusement}, \\textcolor{red}{stress}).\n"
        "    \\textbf{Bottom row}: coloured by participant.\n"
        "    No isotropic regularisation is applied.\n"
        "  }\n"
        "  \\label{fig:fm_umap}\n"
        "\\end{figure}"
    )

    tex_out = Path(args.out_dir) / "fm_umap.tex"
    tex_out.write_text(latex)
    print(f"Saved → {tex_out}")
    print("\n" + latex)


if __name__ == "__main__":
    main()
