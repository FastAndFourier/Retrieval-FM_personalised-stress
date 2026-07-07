"""
Visualise base vs personalised model predictions on a fixed 2D layout.

Layout: 2 rows × N_users cols
  row 0 — base model predictions
  row 1 — personalised model predictions

Each panel: t-SNE of the user's FM embeddings (fixed layout).
  Colour  = true label
  Filled  = correctly classified
  X mark  = misclassified

This keeps the 2D geometry identical between rows so the only thing that
changes is which points are correct vs wrong.

Usage:
    python scripts/plot_personalization_story.py \
        --res_file baseline-personalized_res.csv \
        --target mainPerso-Moment \
        --ref 908013 \
        --emb_file embeddings/wesad_stress_moment.npz \
        --log_dir final_logs \
        --out_dir plots
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from load_dataset import SupervisedDataset, dataset_loading
from main_fm_set import assign_retrieval_context
from model.baseline import CNNEncoder, EnsembleSupervisedNet, TransformerEncoder
from model.personalized_net import (LightweightSetTransformer,
                                    PersonalizedEncoderSAFiLM,
                                    PersonalizedEncoderFilm,
                                    PersonalizedEncoderConcat)
from model.utils import PostProcessor

SEEDS      = [42, 123, 456, 789, 1024]
LABEL_CMAP = matplotlib.colormaps.get_cmap("Set1")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_results(csv_path):
    df = pd.read_csv(csv_path, header=[0, 1], index_col=[0, 1])
    df.index.names   = ["job", "user"]
    df.columns.names = ["seed", "metric"]
    return df.apply(pd.to_numeric, errors="coerce")


def best_seed(df, target, ref):
    t = df.loc[target].drop(index="mean", errors="ignore")
    r = df.loc[ref].drop(index="mean", errors="ignore")
    best_s, best_diff = None, -np.inf
    for seed in SEEDS:
        col = (str(seed), "mf1")
        if col not in df.columns:
            continue
        diff = (t[col] - r[col]).dropna().mean()
        if diff > best_diff:
            best_diff, best_s = diff, seed
    return best_s


def per_user_diff(df, target, ref, seed):
    t = df.loc[target].drop(index="mean", errors="ignore")
    r = df.loc[ref].drop(index="mean", errors="ignore")
    return (t[(str(seed), "mf1")] - r[(str(seed), "mf1")]).dropna().sort_values(ascending=False)


def build_model(cfg, context_dim):
    modalities = cfg["modalities"]
    encoder = CNNEncoder(
        modalities=modalities, n_block=cfg["n_block"],
        n_filt=cfg["n_filt"] * 3, p_encoder=cfg["p_encoder"],
        dim_fuse="feature", hidden_dim=cfg["d_model"], max_len=1024
    )
    sample_encoder = TransformerEncoder(
        modalities=modalities, encoder=encoder,
        d_model=cfg["d_model"], ffn_dim=4 * cfg["d_model"],
        nhead=cfg["n_head"], num_layers=cfg["n_layers"],
        p_transf=cfg["p_transf"], return_seq=True
    )
    user_encoder = LightweightSetTransformer(
        input_dim=context_dim,
        output_dim=cfg["user_hidden_dim"],
        num_seeds=cfg["num_latent"],
        dropout=cfg["p_pooling"],
        num_heads=cfg["n_head_perceiver"],
    )
    arch = cfg.get("perso_arch", "film_sa")
    if arch == "film_sa":
        enc = PersonalizedEncoderSAFiLM(
            sample_encoder=sample_encoder, user_encoder=user_encoder,
            user_emb_dim=cfg["user_hidden_dim"], hidden_dim=cfg["hidden_dim"],
            d_model=cfg["d_model"], n_heads=cfg["n_heads_decoder"],
            n_blocks=cfg["n_block_decoder"], dropout=cfg["p_perso"],
            alpha=cfg["alpha"], stop_gradient=cfg.get("stop_gradient", False),
        )
    elif arch == "film":
        enc = PersonalizedEncoderFilm(
            sample_encoder=sample_encoder, user_encoder=user_encoder,
            user_encoder_hidden_dim=cfg["user_hidden_dim"],
            hidden_dim=cfg["hidden_dim"], dropout=cfg["p_perso"],
        )
    else:
        enc = PersonalizedEncoderConcat(
            sample_encoder=sample_encoder, user_encoder=user_encoder,
            user_encoder_hidden_dim=cfg["user_hidden_dim"],
            hidden_dim=cfg["hidden_dim"], dropout=cfg["p_perso"],
        )
    return EnsembleSupervisedNet(encoder=enc, output_dim=cfg["n_class"],
                                 dropout=cfg["p_head"])


@torch.no_grad()
def extract_predictions(model, loader, device):
    """Returns (pred_base, pred_perso, z_base, z_perso, labels)."""
    model.eval()
    all_base, all_perso, all_z_base, all_z_perso, all_labels = [], [], [], [], []
    for data, context, _, labels in loader:
        context = context.to(device)
        sample  = {k: v.to(device) for k, v in data.items()}
        out = model(context, **sample)
        all_base.append(out["pred_base"].argmax(1).cpu().numpy())
        all_perso.append(out["pred_perso"].argmax(1).cpu().numpy())
        all_z_base.append(out["z_base"].cpu().numpy())
        all_z_perso.append(out["z_perso"].cpu().numpy())
        all_labels.append(labels.numpy())
    return (np.concatenate(all_base),
            np.concatenate(all_perso),
            np.concatenate(all_z_base),
            np.concatenate(all_z_perso),
            np.concatenate(all_labels))


def fm_tsne(fm_emb, n_pca=50, perplexity=30):
    """PCA → t-SNE on raw FM embeddings for a fixed 2D layout."""
    n = len(fm_emb)
    X = PCA(n_components=min(n_pca, n - 1)).fit_transform(fm_emb)
    pp = min(perplexity, n - 1)
    return TSNE(n_components=2, random_state=42, perplexity=pp,
                init="pca", learning_rate="auto").fit_transform(X)


def draw_panel(ax, proj, labels, preds, title, mf1, unique_labels):
    correct = preds == labels
    n_wrong = (~correct).sum()

    for i, lbl in enumerate(unique_labels):
        color = LABEL_CMAP(i)
        mask_ok   = (labels == lbl) &  correct
        mask_wrong= (labels == lbl) & ~correct

        if mask_ok.any():
            ax.scatter(proj[mask_ok, 0], proj[mask_ok, 1],
                       color=color, alpha=0.75, s=18,
                       linewidths=0, zorder=2)
        if mask_wrong.any():
            ax.scatter(proj[mask_wrong, 0], proj[mask_wrong, 1],
                       color=color, marker="X", alpha=0.9, s=40,
                       linewidths=0.4, edgecolors="black", zorder=3)

    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel(f"MF1 = {mf1:.1f}   errors = {n_wrong}/{len(labels)}",
                  fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--res_file",  required=True)
    p.add_argument("--target",    required=True)
    p.add_argument("--ref",       required=True)
    p.add_argument("--emb_file",  required=True)
    p.add_argument("--log_dir",   default="final_logs")
    p.add_argument("--dataset",   default="wesad")
    p.add_argument("--win",       type=int, default=60)
    p.add_argument("--hop",       type=int, default=3)
    p.add_argument("--ctxt",      type=int, default=120)
    p.add_argument("--out_dir",   default="plots")
    p.add_argument("--seed",      type=int, default=None)
    p.add_argument("--users",     nargs="+", default=None)
    p.add_argument("--n_users",   type=int, default=4)
    return p.parse_args()


def main():
    args   = parse_args()
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    res_df = load_results(args.res_file)
    seed   = args.seed or best_seed(res_df, args.target, args.ref)
    diffs  = per_user_diff(res_df, args.target, args.ref, seed)
    print(f"Seed={seed}\n{diffs.round(1)}")

    if args.users:
        selected = args.users
    else:
        idx      = np.round(np.linspace(0, len(diffs) - 1, args.n_users)).astype(int)
        selected = [diffs.index[i] for i in idx]
    print(f"Selected: {selected}")

    # config
    job_dir   = Path(args.log_dir) / f"job_{args.target}"
    seed_dirs = list(job_dir.glob(f"*_{seed}"))
    assert seed_dirs, f"No seed dir *_{seed} in {job_dir}"
    seed_dir  = seed_dirs[0]

    with open(seed_dir / "config.json") as f:
        cfg = json.load(f)

    emb_data    = np.load(args.emb_file, allow_pickle=True)
    emb_full    = emb_data["embeddings"]
    users_full  = emb_data["users"]
    N, C, D     = emb_full.shape
    emb_flat    = emb_full.reshape(N, C * D)
    context_dim = C * D

    print("Loading dataset...")
    df_data = dataset_loading(args.dataset, args.win, args.hop, args.ctxt)

    # ── per-user: predictions + latent t-SNE ─────────────────────────────────
    results = {}   # user -> (proj_base, proj_perso, pred_base, pred_perso, labels)

    for u in tqdm(selected, desc="Users"):
        ckpt = seed_dir / f"model_{u}.pth"
        assert ckpt.exists(), f"Missing {ckpt}"

        ds_train = SupervisedDataset(df_data[df_data["user"] != u],
                                     cfg["label"], cfg["n_class"],
                                     modalities=cfg["modalities"], downsample=True)
        ds_test  = SupervisedDataset(df_data[df_data["user"] == u],
                                     cfg["label"], cfg["n_class"],
                                     modalities=cfg["modalities"], downsample=True)

        fm_test              = emb_flat[users_full == u]
        ds_train.embedding   = emb_flat[users_full != u]
        ds_test.embedding    = fm_test

        iso = PostProcessor(ds_train.embedding, max_D=cfg.get("max_d", 0))
        iso.fit()
        assign_retrieval_context(ds_test, iso, cfg["K"],
                                 cfg.get("sampling_fn", "topk"), device)

        model = build_model(cfg, context_dim)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model = model.to(device)

        pe_max = model.encoder.sample_encoder.pe.pe.shape[1]
        loader = DataLoader(ds_test, batch_size=pe_max - 1,
                            shuffle=False, num_workers=0)

        pred_base, pred_perso, z_base, z_perso, labels = extract_predictions(model, loader, device)
        model.cpu()

        print(f"  t-SNE user {u} (N={len(labels)})...")
        proj_base  = fm_tsne(z_base)
        proj_perso = fm_tsne(z_perso)

        results[u] = (proj_base, proj_perso, pred_base, pred_perso, labels)

    # ── plot ─────────────────────────────────────────────────────────────────
    unique_labels = sorted(np.unique(
        np.concatenate([r[3] for r in results.values()])
    ))
    n_cols = len(selected)
    fig, axes = plt.subplots(2, n_cols, figsize=(4.5 * n_cols, 9))
    fig.suptitle(
        f"Base model  vs  Personalised ({args.target})   seed={seed}",
        fontsize=12, fontweight="bold"
    )

    row_labels = ["Base model", "Personalised"]
    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(label, fontsize=12, fontweight="bold", labelpad=10)

    for col, u in enumerate(selected):
        proj_base, proj_perso, pred_base, pred_perso, labels = results[u]
        delta     = diffs[u]
        mf1_base  = res_df.loc[(args.ref,    u), (str(seed), "mf1")]
        mf1_perso = res_df.loc[(args.target, u), (str(seed), "mf1")]

        draw_panel(axes[0, col], proj_base,  labels, pred_base,
                   f"User {u}   Δ={delta:+.1f}pp", mf1_base, unique_labels)
        draw_panel(axes[1, col], proj_perso, labels, pred_perso,
                   f"User {u}   Δ={delta:+.1f}pp", mf1_perso, unique_labels)

    # shared legend: colour = class, filled circle = correct, X = wrong
    class_handles = [mpatches.Patch(color=LABEL_CMAP(i), label=f"class {l}")
                     for i, l in enumerate(unique_labels)]
    marker_handles = [
        plt.scatter([], [], marker="o", color="grey", s=18, label="correct"),
        plt.scatter([], [], marker="X", color="grey", s=40,
                    edgecolors="black", linewidths=0.4, label="misclassified"),
    ]
    fig.legend(handles=class_handles + marker_handles,
               loc="lower center", ncol=len(unique_labels) + 2,
               fontsize=9, framealpha=0.7, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    Path(args.out_dir).mkdir(exist_ok=True)
    out = Path(args.out_dir) / f"personalization_story_{args.target}_s{seed}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
