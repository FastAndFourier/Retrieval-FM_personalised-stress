"""
For the (seed, user) with the highest macro-F1 gain of --target over --ref,
load the trained model and plot UMAPs of 4 intermediate representations:
  (a) FM embedding
  (b) user embedding (pooled SetTransformer output)
  (c) pooled representation after FiLM + self-attention blocks
  (d) pooled base-model representation (before prediction head)

Usage:
    python scripts/plot_user_embeddings.py \
        --res_file baseline-personalized_res.csv \
        --target mainPerso-Moment \
        --ref 908013 \
        --log_dir final_logs \
        --emb_file embeddings/wesad_stress_moment.npz \
        --out_dir plots
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import umap

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from load_dataset import SupervisedDataset, dataset_loading
from main_fm_set import assign_retrieval_context
from model.baseline import CNNEncoder, EnsembleSupervisedNet, PositionalEncoding, TransformerEncoder
from model.personalized_net import (LightweightSetTransformer,
                                    PersonalizedEncoderSAFiLM,
                                    PersonalizedEncoderFilm,
                                    PersonalizedEncoderConcat)
from model.utils import PostProcessor

SEEDS   = [42, 123, 456, 789, 1024]
CMAP    = matplotlib.colormaps.get_cmap("Set1")


# ---------------------------------------------------------------------------
# Result CSV helpers
# ---------------------------------------------------------------------------

def load_results(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, header=[0, 1], index_col=[0, 1])
    df.index.names   = ["job", "user"]
    df.columns.names = ["seed", "metric"]
    return df.apply(pd.to_numeric, errors="coerce")


def best_seed_user(df: pd.DataFrame, target: str, ref: str):
    target_df = df.loc[target].drop(index="mean", errors="ignore")
    ref_df    = df.loc[ref].drop(index="mean", errors="ignore")

    best_seed, best_user, best_diff = None, None, -np.inf
    for seed in SEEDS:
        col = (str(seed), "mf1")
        if col not in df.columns:
            continue
        diff = (target_df[col] - ref_df[col]).dropna()
        if diff.empty:
            continue
        u = diff.idxmax()
        if diff[u] > best_diff:
            best_diff, best_seed, best_user = diff[u], seed, u

    return best_seed, best_user, best_diff


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

def build_model(cfg: dict, context_dim: int) -> EnsembleSupervisedNet:
    modalities = cfg["modalities"]
    ffn_dim    = 4 * cfg["d_model"]

    encoder = CNNEncoder(
        modalities=modalities, n_block=cfg["n_block"],
        n_filt=cfg["n_filt"] * 3, p_encoder=cfg["p_encoder"],
        dim_fuse="feature", hidden_dim=cfg["d_model"], max_len=1024
    )
    sample_encoder = TransformerEncoder(
        modalities=modalities, encoder=encoder,
        d_model=cfg["d_model"], ffn_dim=ffn_dim, nhead=cfg["n_head"],
        num_layers=cfg["n_layers"], p_transf=cfg["p_transf"], return_seq=True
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
        perso_enc = PersonalizedEncoderSAFiLM(
            sample_encoder=sample_encoder,
            user_encoder=user_encoder,
            user_emb_dim=cfg["user_hidden_dim"],
            hidden_dim=cfg["hidden_dim"],
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads_decoder"],
            n_blocks=cfg["n_block_decoder"],
            dropout=cfg["p_perso"],
            alpha=cfg["alpha"],
            stop_gradient=cfg.get("stop_gradient", False),
        )
    elif arch == "film":
        perso_enc = PersonalizedEncoderFilm(
            sample_encoder=sample_encoder,
            user_encoder=user_encoder,
            user_encoder_hidden_dim=cfg["user_hidden_dim"],
            hidden_dim=cfg["hidden_dim"],
            dropout=cfg["p_perso"],
        )
    else:
        perso_enc = PersonalizedEncoderConcat(
            sample_encoder=sample_encoder,
            user_encoder=user_encoder,
            user_encoder_hidden_dim=cfg["user_hidden_dim"],
            hidden_dim=cfg["hidden_dim"],
            dropout=cfg["p_perso"],
        )

    return EnsembleSupervisedNet(
        encoder=perso_enc,
        output_dim=cfg["n_class"],
        dropout=cfg["p_head"],
    )


# ---------------------------------------------------------------------------
# Embedding extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_embeddings(model, loader, device):
    model.eval()
    enc = model.encoder   # PersonalizedEncoderSAFiLM (or variant)

    all_z_user, all_z_film, all_z_base, all_labels = [], [], [], []

    for data, context, _, labels in tqdm(loader, desc="Extracting embeddings"):
        context = context.to(device)
        sample  = {k: v.to(device) for k, v in data.items()}

        # (b) user embedding
        z_user = enc.user_encoder(context)
        if z_user.dim() == 3:
            z_user = z_user.mean(dim=1)              # (B, user_hidden_dim)

        # shared sample encoder
        z_sample = enc.sample_encoder(**sample)      # (B, seq, d_model)

        # (d) base model pooled
        z_base = z_sample.max(dim=1)[0]              # (B, d_model)

        # (c) after FiLM SA
        z_fuse = z_sample
        for film_block in enc.film_blocks:
            z_fuse = film_block(z_fuse, z_user)
        if z_fuse.dim() == 3:
            z_fuse = z_fuse.max(dim=1)[0]            # (B, d_model)

        all_z_user.append(z_user.cpu().numpy())
        all_z_film.append(z_fuse.cpu().numpy())
        all_z_base.append(z_base.cpu().numpy())
        all_labels.append(labels.numpy())

    return (
        np.concatenate(all_z_user),
        np.concatenate(all_z_film),
        np.concatenate(all_z_base),
        np.concatenate(all_labels),
    )


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def scatter(ax, proj, labels, title):
    unique = np.unique(labels)
    for i, lbl in enumerate(unique):
        mask = labels == lbl
        ax.scatter(proj[mask, 0], proj[mask, 1],
                   color=CMAP(i), label=str(lbl),
                   alpha=0.6, s=10)
    ax.legend(markerscale=2, fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_grid(fm_emb, z_user, z_film, z_base, labels, title, out_path):
    panels = [
        (fm_emb, "(a) FM embedding"),
        (z_user, "(b) User embedding"),
        (z_film, "(c) After FiLM + SA"),
        (z_base, "(d) Base model pooled"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    fig.suptitle(title, fontsize=11, fontweight="bold")

    for ax, (X, name) in zip(axes.flat, panels):
        print(f"  UMAP {name} ...")
        proj = umap.UMAP(random_state=42, verbose=False).fit_transform(X)
        scatter(ax, proj, labels, name)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--res_file",  required=True)
    p.add_argument("--target",    required=True, help="Target job name")
    p.add_argument("--ref",       required=True, help="Reference job name")
    p.add_argument("--log_dir",   default="final_logs")
    p.add_argument("--emb_file",  default=None,
                   help="Precomputed FM embedding .npz (overrides config emb_file)")
    p.add_argument("--dataset",   default="wesad")
    p.add_argument("--win",       type=int, default=60)
    p.add_argument("--hop",       type=int, default=3)
    p.add_argument("--ctxt",      type=int, default=120)
    p.add_argument("--out_dir",   default="plots")
    p.add_argument("--batch_size",type=int, default=256)
    p.add_argument("--seed",      type=int, default=None,
                   help="Override seed (default: best from res_file)")
    p.add_argument("--user",      default=None,
                   help="Override user (default: best from res_file)")
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── (1) find best seed / user ────────────────────────────────────────────
    df             = load_results(args.res_file)
    seed, user, mf1_diff = best_seed_user(df, args.target, args.ref)
    seed = args.seed or seed
    user = args.user or user

    print(f"Target seed={seed}  user={user}  ΔMF1={mf1_diff:.2f}")

    # ── (2) load config + checkpoint ─────────────────────────────────────────
    job_dir   = Path(args.log_dir) / f"job_{args.target}"
    seed_dirs = list(job_dir.glob(f"*_{seed}"))
    assert seed_dirs, f"No seed directory matching *_{seed} in {job_dir}"
    seed_dir  = seed_dirs[0]

    with open(seed_dir / "config.json") as f:
        cfg = json.load(f)

    ckpt_path = seed_dir / f"model_{user}.pth"
    assert ckpt_path.exists(), f"Checkpoint not found: {ckpt_path}"

    # derive context_dim from the actual embedding file (C×D after iso, max_d=0 → same as flat)
    _tmp = np.load(args.emb_file or cfg.get("emb_file"), allow_pickle=True)
    _N, _C, _D = _tmp["embeddings"].shape
    context_dim = _C * _D

    model = build_model(cfg, context_dim)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model = model.to(device)
    print(f"Loaded {ckpt_path}")

    # ── (3) dataset + embeddings ─────────────────────────────────────────────
    print("Loading dataset...")
    df_data = dataset_loading(args.dataset, args.win, args.hop, args.ctxt)

    dataset_train = SupervisedDataset(
        df_data[df_data["user"] != user], cfg["label"], cfg["n_class"],
        modalities=cfg["modalities"], downsample=True
    )
    dataset_test = SupervisedDataset(
        df_data[df_data["user"] == user], cfg["label"], cfg["n_class"],
        modalities=cfg["modalities"], downsample=True
    )

    emb_path = args.emb_file or cfg.get("emb_file")
    assert emb_path and Path(emb_path).exists(), f"Embedding file not found: {emb_path}"

    emb_data  = np.load(emb_path, allow_pickle=True)
    emb_full  = emb_data["embeddings"]                       # (N, C, D)
    users_full = emb_data["users"]

    # flatten channels (match channel_pool=concat)
    N, C, D   = emb_full.shape
    emb_flat  = emb_full.reshape(N, C * D)

    dataset_train.embedding = emb_flat[users_full != user]
    dataset_test.embedding  = emb_flat[users_full == user]
    fm_emb = dataset_test.embedding.copy()                   # (a)

    # ── (4) iso + retrieval context ──────────────────────────────────────────
    iso = PostProcessor(dataset_train.embedding, max_D=cfg.get("max_d", 0))
    iso.fit()
    assign_retrieval_context(
        dataset_test, iso, cfg["K"], cfg.get("sampling_fn", "topk"), device
    )

    # ── (5) extract embeddings ───────────────────────────────────────────────
    # PE is indexed by batch size (transpose quirk) — must stay below max_len=240
    pe_max = model.encoder.sample_encoder.pe.pe.shape[1]
    safe_bs = min(args.batch_size, pe_max - 1)
    loader = DataLoader(dataset_test, batch_size=safe_bs,
                        shuffle=False, num_workers=0)

    z_user, z_film, z_base, labels = extract_embeddings(model, loader, device)

    # ── (6) plot ─────────────────────────────────────────────────────────────
    Path(args.out_dir).mkdir(exist_ok=True)
    title    = f"{args.target}  seed={seed}  user={user}  ΔMF1={mf1_diff:.1f}"
    out_path = Path(args.out_dir) / f"emb_viz_{args.target}_s{seed}_u{user}.png"
    plot_grid(fm_emb, z_user, z_film, z_base, labels, title, str(out_path))


if __name__ == "__main__":
    main()
