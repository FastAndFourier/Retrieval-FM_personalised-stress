"""
Per-sample cosine similarity matrix of FM embeddings.
Samples sorted by user (blocks) then by label (sub-blocks).
Colour bars on axes annotate user and label identity.

Usage:
    python scripts/plot_similarity_matrix.py --file embeddings/wesad_stress_moment.npz
    python scripts/plot_similarity_matrix.py --file embeddings/wesad.npz --channel_pool --downsample 8 --max_d 7
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import BoundaryNorm

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).parent.parent))
from model.utils import PostProcessor


USER_CMAP  = matplotlib.colormaps.get_cmap("tab20")
LABEL_CMAP = matplotlib.colormaps.get_cmap("Set1")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cosine_similarity(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_n = X / np.clip(norms, 1e-8, None)
    return X_n @ X_n.T


def sort_indices(users: np.ndarray, labels: np.ndarray):
    """Sort by user first, then by label within each user."""
    return np.lexsort((labels, users))


def block_boundaries(values: np.ndarray):
    """Return start indices of each contiguous block."""
    return np.where(np.concatenate([[True], values[1:] != values[:-1]]))[0]


def draw_color_bar(ax, values, unique_vals, cmap, orientation="left", width=0.02):
    """
    Draw a thin colour strip next to the similarity matrix to annotate
    user or label identity.
    orientation: 'left' (user bar) or 'bottom' (label bar) — both drawn
    on the axes directly as a separate inset axes handled by the caller.
    Returns a list of (color, label) for legend building.
    """
    N = len(values)
    colors = np.array([cmap(i % 20) for i, v in
                       enumerate(unique_vals)])[
                           [np.searchsorted(unique_vals, v) for v in values]]
    return colors


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def process(npz_path: str, out_dir: str, channel_pool: bool,
            downsample: int, max_d: int | None, iso: bool):

    data = np.load(npz_path, allow_pickle=True)
    embeddings = data["embeddings"]   # (N, C, D)
    labels     = data["labels"]       # (N,)
    users      = data["users"]        # (N,)

    if downsample > 1:
        embeddings = embeddings[::downsample]
        labels     = labels[::downsample]
        users      = users[::downsample]

    N, C, D = embeddings.shape
    name = Path(npz_path).stem
    print(f"\n{name}  shape={embeddings.shape}  users={len(np.unique(users))}")

    X = embeddings.mean(axis=1) if channel_pool else embeddings.reshape(N, C * D)

    if iso:
        proc = PostProcessor(X, max_D=max_d)
        proc.fit()
        X = proc.transform(X)
        print(f"  Applied global iso  D={proc.max_D}")

    # ── Sort ────────────────────────────────────────────────────────────────
    idx       = sort_indices(users, labels)
    X_sorted  = X[idx]
    u_sorted  = users[idx]
    l_sorted  = labels[idx]

    sim = cosine_similarity(X_sorted)   # (N, N)

    # ── Color strips ────────────────────────────────────────────────────────
    unique_users  = np.unique(u_sorted)
    unique_labels = np.unique(l_sorted)

    user_colors  = np.array([USER_CMAP(i % 20)  for i in range(len(unique_users))])
    label_colors = np.array([LABEL_CMAP(i % 9)  for i in range(len(unique_labels))])

    u_strip = user_colors [[np.searchsorted(unique_users,  u) for u in u_sorted]]  # (N,4)
    l_strip = label_colors[[np.searchsorted(unique_labels, l) for l in l_sorted]]  # (N,4)

    # ── Figure layout ───────────────────────────────────────────────────────
    # Main matrix + two color strips (left=user, right=label) + colorbars
    strip_w = max(4, N // 50)   # strip width in pixels, minimum 4
    fig_px  = min(N + 2 * strip_w + 40, 2000)
    fig_in  = fig_px / 150

    fig = plt.figure(figsize=(fig_in + 2, fig_in + 1.5))

    # GridSpec: [user_strip | label_strip | matrix]  (cols) x [matrix | label_strip | user_strip] (rows)
    strip_rel = strip_w / fig_px
    gs = fig.add_gridspec(
        3, 3,
        width_ratios  =[strip_rel, strip_rel, 1 - 2 * strip_rel],
        height_ratios =[1 - 2 * strip_rel, strip_rel, strip_rel],
        hspace=0.01, wspace=0.01,
        left=0.08, right=0.98, top=0.93, bottom=0.02
    )

    ax_mat    = fig.add_subplot(gs[0, 2])
    ax_uleft  = fig.add_subplot(gs[0, 0])   # user strip (left)
    ax_lleft  = fig.add_subplot(gs[0, 1])   # label strip (left)
    ax_lbot   = fig.add_subplot(gs[1, 2])   # label strip (bottom)
    ax_ubot   = fig.add_subplot(gs[2, 2])   # user strip (bottom)

    # similarity matrix
    ax_mat.imshow(sim, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                  interpolation="nearest")
    ax_mat.set_xticks([])
    ax_mat.set_yticks([])

    # user strip left  (N rows, 1 col)
    ax_uleft.imshow(u_strip[:, None, :], aspect="auto", interpolation="nearest")
    ax_uleft.set_xticks([])
    ax_uleft.set_yticks([])
    ax_uleft.set_ylabel("user", fontsize=7, labelpad=2)

    # label strip left
    ax_lleft.imshow(l_strip[:, None, :], aspect="auto", interpolation="nearest")
    ax_lleft.set_xticks([])
    ax_lleft.set_yticks([])
    ax_lleft.set_ylabel("label", fontsize=7, labelpad=2)

    # label strip bottom (1 row, N cols)
    ax_lbot.imshow(l_strip[None, :, :], aspect="auto", interpolation="nearest")
    ax_lbot.set_xticks([])
    ax_lbot.set_yticks([])

    # user strip bottom
    ax_ubot.imshow(u_strip[None, :, :], aspect="auto", interpolation="nearest")
    ax_ubot.set_xticks([])
    ax_ubot.set_yticks([])

    # ── Block separator lines ────────────────────────────────────────────────
    user_bounds  = block_boundaries(u_sorted)
    label_bounds = block_boundaries(l_sorted)

    for b in user_bounds[1:]:
        ax_mat.axhline(b - 0.5, color="white", lw=1.0, alpha=0.8)
        ax_mat.axvline(b - 0.5, color="white", lw=1.0, alpha=0.8)

    for b in label_bounds[1:]:
        ax_mat.axhline(b - 0.5, color="white", lw=0.4, alpha=0.4, linestyle="--")
        ax_mat.axvline(b - 0.5, color="white", lw=0.4, alpha=0.4, linestyle="--")

    # ── Legends ──────────────────────────────────────────────────────────────
    user_patches  = [mpatches.Patch(color=user_colors[i],  label=str(u))
                     for i, u in enumerate(unique_users)]
    label_patches = [mpatches.Patch(color=label_colors[i], label=str(l))
                     for i, l in enumerate(unique_labels)]

    fig.legend(handles=user_patches,  title="User",
               loc="upper left",  bbox_to_anchor=(0.0, 1.0),
               fontsize=6, title_fontsize=7,
               ncol=max(1, len(unique_users) // 8),
               framealpha=0.7)
    fig.legend(handles=label_patches, title="Label",
               loc="upper right", bbox_to_anchor=(1.0, 1.0),
               fontsize=7, title_fontsize=7, framealpha=0.7)

    iso_tag = f"_iso{proc.max_D if iso else ''}" if iso else ""
    title = f"{name}  —  cosine similarity{iso_tag}  (N={N})"
    fig.suptitle(title, fontsize=10, fontweight="bold", y=0.995)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}_simmat{iso_tag}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--file",         required=True, help=".npz embedding file")
    p.add_argument("--out_dir",      default="plots")
    p.add_argument("--channel_pool", action="store_true",
                   help="Mean-pool channels → (N, D) instead of (N, C*D)")
    p.add_argument("--downsample",   type=int, default=1,
                   help="Take every Nth sample (use to keep matrix manageable)")
    p.add_argument("--max_d",        type=int, default=None,
                   help="Components removed by isotropic post-processing")
    p.add_argument("--iso",          action="store_true",
                   help="Apply global isotropic post-processing before computing similarity")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process(args.file, args.out_dir, args.channel_pool,
            args.downsample, args.max_d, args.iso)
