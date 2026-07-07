"""
UMAP visualisations of (N, C, D) embeddings.

For each .npz in embeddings/, produces one figure with 3 rows × 2 cols:
  rows : raw | isotropic D=2 | isotropic D=effective_dim
  cols : coloured by label  |  coloured by user

Usage:
    python scripts/plot_embeddings.py                      # all files in embeddings/
    python scripts/plot_embeddings.py --files embeddings/wesad_stress_moment.npz
    python scripts/plot_embeddings.py --out_dir plots/
"""

import argparse
import os
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import umap
from sklearn.decomposition import PCA

matplotlib.use("Agg")
cmap = matplotlib.colormaps.get_cmap("tab20")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def all_but_the_top(X: np.ndarray, D: int) -> np.ndarray:
    """Remove top-D principal components (isotropic / AbTT)."""
    X = X - X.mean(axis=0)
    V = PCA(n_components=D).fit(X).components_  # (D, d)
    return X - (X @ V.T) @ V                    # (N, d) - projection onto top-D subspace


def participation_ratio(eigenvalues: np.ndarray) -> float:
    return float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())


def effective_dim(X: np.ndarray) -> int:
    """D that maximises participation ratio after removing top-D components."""
    X_c = X - X.mean(axis=0)
    eigenvalues = PCA().fit(X_c).explained_variance_
    prs = [
        participation_ratio(eigenvalues[d:])
        for d in range(len(eigenvalues))
    ]
    return int(np.argmax(prs))


def scatter(ax, proj, color_by, title):
    unique = np.unique(color_by)
    for i, val in enumerate(unique):
        mask = color_by == val
        ax.scatter(proj[mask, 0], proj[mask, 1],
                   label=str(val), alpha=0.5, s=4,
                   color=cmap(i % 20))
    ax.legend(markerscale=3, fontsize=7, loc="best",
              ncol=max(1, len(unique) // 10))
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def process(npz_path: str, out_dir: str, channel_pool:bool, downsample:int=1):
    data = np.load(npz_path, allow_pickle=True)

    embeddings = data["embeddings"]   # (N, C, D)
    labels     = data["labels"]       # (N,)
    users      = data["users"]        # (N,)
    modalities = data["modalities"]   # (C,)

    if downsample>1:
        embeddings = embeddings[::downsample]
        labels = labels[::downsample]
        users = users[::downsample]


    N, C, D = embeddings.shape
    name = Path(npz_path).stem        # e.g. wesad_stress_moment
    print(f"\n{name}  —  shape {embeddings.shape}")

    # flatten channels: (N, C*D)
    if channel_pool:
        X = np.mean(embeddings, axis=1)
    else:
        X = embeddings.reshape(N, C * D)

    # --- compute isotropic variants ---
    d_eff = effective_dim(X)
    print(f"  Effective dim (argmax PR): {d_eff}")

    X_iso2   = all_but_the_top(X, D=7)
    X_iso_ed = all_but_the_top(X, D=d_eff)

    # --- UMAP projections ---
    # reducer = umap.UMAP(n_components=2, random_state=42, verbose=False)

    # print("  UMAP raw...")
    # proj_raw   = reducer.fit_transform(X)
    # print("  UMAP iso D=2...")
    # proj_iso2  = reducer.fit_transform(X_iso2)
    # print(f"  UMAP iso D={d_eff}...")
    # proj_iso_ed = reducer.fit_transform(X_iso_ed)

    proj_raw = umap.UMAP().fit_transform(X)
    proj_iso2 = umap.UMAP().fit_transform(X_iso2)
    proj_iso_ed = umap.UMAP().fit_transform(X_iso_ed)

    # --- plot ---
    fig, axes = plt.subplots(3, 2, figsize=(10, 13))
    fig.suptitle(name, fontsize=12, fontweight="bold")

    rows = [
        (proj_raw,    f"Raw  (C×D = {C}×{D})"),
        (proj_iso2,   "Isotropic  D=7"),
        (proj_iso_ed, f"Isotropic  D={d_eff}  (effective dim)"),
    ]

    for row_idx, (proj, row_title) in enumerate(rows):
        scatter(axes[row_idx, 0], proj, labels,
                f"{row_title}\nby label")
        scatter(axes[row_idx, 1], proj, users,
                f"{row_title}\nby user")

    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}_umap.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", default=None,
                   help="Specific .npz files (default: all in --emb_dir)")
    p.add_argument("--emb_dir", default="embeddings",
                   help="Directory to scan for .npz files")
    p.add_argument("--channel_pool", action="store_true",
                   help="Consider channel-pooled (N, D) embeddings rather than (N, D*C) ones")
    p.add_argument("--downsample", type=int, default=1,
                   help="Downsample factor")
    p.add_argument("--out_dir", default="plots",
                   help="Output directory for PNG figures")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.files:
        files = args.files
    else:
        files = sorted(Path(args.emb_dir).glob("*.npz"))

    if not files:
        print("No .npz files found.")
        raise SystemExit(1)

    for f in files:
        process(str(f), args.out_dir, args.channel_pool, args.downsample)
