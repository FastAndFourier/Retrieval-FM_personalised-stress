"""
3-column teaser figure comparing representation spaces.

Col 1 — Non-personalized (SupervisedNet, job_baselinePlot_)
Col 2 — Foundation-model embeddings (raw latent or linear-probe logits)
Col 3 — Personalized (EnsembleSupervisedNet, job_mainPerso-*)

--repr latent|logits applies to cols 1 & 2; col 3 is always latent (z_perso).
Target user is highlighted with star markers + black edge.

Usage:
    python scripts/plot_teaser_figure.py \
        --user 2 \
        --baseline_dir final_logs/job_baselinePlot_ \
        --perso_dir    final_logs/job_mainPerso-Hubert/hubert_1024 \
        --emb_file     embeddings/wesad_stress_hubert.npz \
        --repr         latent \
        --out_dir      plots
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from tqdm import tqdm

matplotlib.use("Agg")
import umap

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from load_dataset import SupervisedDataset, dataset_loading
from main_fm_set import assign_retrieval_context
from model.baseline import (CNNEncoder, TransformerEncoder,
                             SupervisedNet, EnsembleSupervisedNet)
from model.personalized_net import (LightweightSetTransformer,
                                    PersonalizedEncoderSAFiLM,
                                    PersonalizedEncoderFilm,
                                    PersonalizedEncoderConcat)
from model.utils import PostProcessor

LABEL_COLORS = ["#4C72B0", "#DD8452", "#55A868"]
OTHER_ALPHA  = 0.30
TARGET_ALPHA = 0.90
OTHER_SIZE   = 10
TARGET_SIZE  = 130


# ── model builders ───────────────────────────────────────────────────────────

def build_baseline(cfg: dict) -> SupervisedNet:
    encoder = CNNEncoder(
        modalities=cfg["modalities"], n_block=cfg["n_block"],
        n_filt=cfg["n_filt"] * 3, p_encoder=cfg["p_encoder"],
        dim_fuse="feature", hidden_dim=cfg["d_model"], max_len=1024,
    )
    sample_enc = TransformerEncoder(
        modalities=cfg["modalities"], encoder=encoder,
        d_model=cfg["d_model"], ffn_dim=4 * cfg["d_model"],
        nhead=cfg["n_head"], num_layers=cfg["n_layers"],
        p_transf=cfg["p_transf"], return_seq=False,
    )
    return SupervisedNet(encoder=sample_enc, output_dim=cfg["n_class"],
                         dropout=cfg["p_head"])


def build_perso(cfg: dict, context_dim: int) -> EnsembleSupervisedNet:
    encoder = CNNEncoder(
        modalities=cfg["modalities"], n_block=cfg["n_block"],
        n_filt=cfg["n_filt"] * 3, p_encoder=cfg["p_encoder"],
        dim_fuse="feature", hidden_dim=cfg["d_model"], max_len=1024,
    )
    sample_enc = TransformerEncoder(
        modalities=cfg["modalities"], encoder=encoder,
        d_model=cfg["d_model"], ffn_dim=4 * cfg["d_model"],
        nhead=cfg["n_head"], num_layers=cfg["n_layers"],
        p_transf=cfg["p_transf"], return_seq=True,
    )
    user_enc = LightweightSetTransformer(
        input_dim=context_dim,
        output_dim=cfg["user_hidden_dim"],
        num_seeds=cfg["num_latent"],
        dropout=cfg["p_pooling"],
        num_heads=cfg["n_head_perceiver"],
    )
    arch = cfg.get("perso_arch", "film_sa")
    if arch == "film_sa":
        enc = PersonalizedEncoderSAFiLM(
            sample_encoder=sample_enc, user_encoder=user_enc,
            user_emb_dim=cfg["user_hidden_dim"], hidden_dim=cfg["hidden_dim"],
            d_model=cfg["d_model"], n_heads=cfg["n_heads_decoder"],
            n_blocks=cfg["n_block_decoder"], dropout=cfg["p_perso"],
            alpha=cfg["alpha"], stop_gradient=cfg.get("stop_gradient", False),
        )
    elif arch == "film":
        enc = PersonalizedEncoderFilm(
            sample_encoder=sample_enc, user_encoder=user_enc,
            user_encoder_hidden_dim=cfg["user_hidden_dim"],
            hidden_dim=cfg["hidden_dim"], dropout=cfg["p_perso"],
        )
    else:
        enc = PersonalizedEncoderConcat(
            sample_encoder=sample_enc, user_encoder=user_enc,
            user_encoder_hidden_dim=cfg["user_hidden_dim"],
            hidden_dim=cfg["hidden_dim"], dropout=cfg["p_perso"],
        )
    return EnsembleSupervisedNet(
        encoder=enc, output_dim=cfg["n_class"], dropout=cfg["p_head"],
        weighting_mode=cfg.get("weighting_mode", "perso_only"),
    )


# ── extraction ───────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_baseline(model, dataset, device, mode="latent", batch_size=256):
    model.eval()
    # PE is indexed by batch size (transpose quirk) — cap below max_len
    pe_max     = model.encoder.pe.pe.shape[1]
    batch_size = min(batch_size, pe_max - 1)
    reps, preds, labels = [], [], []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for data, _ctx, _u, lbl in tqdm(loader, desc=f"Baseline [{mode}]", leave=False):
        sample = {k: v.to(device) for k, v in data.items()}
        z_lat  = model.encoder(**sample)              # (B, d_model)
        logits = model.classif_head(z_lat)            # (B, n_class)
        z      = logits if mode == "logits" else z_lat
        reps.append(z.cpu().numpy())
        preds.append(logits.argmax(1).cpu().numpy())
        labels.append(lbl.numpy())
    return np.concatenate(reps), np.concatenate(preds), np.concatenate(labels)


@torch.no_grad()
def extract_perso(model, dataset, device, batch_size=128):
    model.eval()
    pe_max     = model.encoder.sample_encoder.pe.pe.shape[1]
    batch_size = min(batch_size, pe_max - 1)
    reps, preds, labels = [], [], []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for data, ctx, _u, lbl in tqdm(loader, desc="Perso [latent]", leave=False):
        ctx    = ctx.to(device)
        sample = {k: v.to(device) for k, v in data.items()}
        out    = model(ctx, **sample)
        reps.append(out["z_perso"].cpu().numpy())
        preds.append(out["pred"].argmax(1).cpu().numpy())
        labels.append(lbl.numpy())
    return np.concatenate(reps), np.concatenate(preds), np.concatenate(labels)


def fm_representations(emb_flat, labels, user_arr, target_user, mode="latent"):
    train_mask = user_arr != str(target_user)
    scaler     = StandardScaler().fit(emb_flat[train_mask])
    clf        = LogisticRegression(max_iter=500, C=1.0).fit(
        scaler.transform(emb_flat[train_mask]), labels[train_mask]
    )
    fm_preds = clf.predict(scaler.transform(emb_flat))
    if mode == "logits":
        return clf.predict_proba(scaler.transform(emb_flat)), fm_preds
    return emb_flat, fm_preds


# ── scatter ──────────────────────────────────────────────────────────────────

USER_CMAP = matplotlib.colormaps.get_cmap("tab20")


from sklearn.metrics import f1_score


def _mf1(labels, preds, mask):
    return f1_score(labels[mask], preds[mask], average="macro") * 100


def scatter_by_label(ax, proj, labels, user_arr, target_user, title):
    target_mask = user_arr == str(target_user)
    for i, lbl in enumerate(np.unique(labels)):
        color    = LABEL_COLORS[i % len(LABEL_COLORS)]
        lbl_mask = labels == lbl
        m = lbl_mask & ~target_mask
        if m.any():
            ax.scatter(proj[m, 0], proj[m, 1],
                       c=color, alpha=OTHER_ALPHA, s=OTHER_SIZE, linewidths=0)
        m = lbl_mask & target_mask
        if m.any():
            ax.scatter(proj[m, 0], proj[m, 1],
                       c=color, alpha=TARGET_ALPHA, s=TARGET_SIZE,
                       marker="*", edgecolors="black", linewidths=0.7,
                       label=f"class {lbl}")

    ax.legend(title=f"★ user {target_user}", title_fontsize=8,
              fontsize=8, framealpha=0.75, markerscale=0.9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])


def scatter_by_user(ax, proj, user_arr, target_user, title):
    unique_users  = np.unique(user_arr)
    user_color    = {u: USER_CMAP(i / max(len(unique_users) - 1, 1))
                     for i, u in enumerate(unique_users)}
    target_mask   = user_arr == str(target_user)

    # other users first so target user is drawn on top
    for u in unique_users:
        if u == str(target_user):
            continue
        m = user_arr == u
        ax.scatter(proj[m, 0], proj[m, 1],
                   c=[user_color[u]], alpha=OTHER_ALPHA, s=OTHER_SIZE, linewidths=0)

    # target user — stars
    m = target_mask
    ax.scatter(proj[m, 0], proj[m, 1],
               c=[user_color[str(target_user)]], alpha=TARGET_ALPHA, s=TARGET_SIZE,
               marker="*", edgecolors="black", linewidths=0.7,
               label=f"user {target_user}")

    ax.legend(title="★ target", title_fontsize=8, fontsize=8,
              framealpha=0.75, markerscale=0.9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])


def scatter_by_correctness(ax, proj, labels, preds, user_arr, target_user, title):
    """Green = correct, red = wrong. Target user drawn as stars."""
    target_mask = user_arr == str(target_user)
    correct     = labels == preds

    for is_target, marker, size, alpha, edge in [
        (False, "o", OTHER_SIZE,  OTHER_ALPHA,  0.0),
        (True,  "*", TARGET_SIZE, TARGET_ALPHA, 0.7),
    ]:
        mask_u = target_mask if is_target else ~target_mask
        for is_correct, color, lbl_txt in [
            (True,  "#2ca02c", "correct"),
            (False, "#d62728", "wrong"),
        ]:
            m = mask_u & (correct == is_correct)
            if not m.any():
                continue
            kw = dict(c=color, alpha=alpha, s=size, marker=marker, linewidths=edge)
            if is_target:
                kw["edgecolors"] = "black"
                kw["label"]      = lbl_txt
            ax.scatter(proj[m, 0], proj[m, 1], **kw)

    target_mf1 = _mf1(labels, preds, target_mask)
    ax.legend(title=f"★ user {target_user}\nMF1={target_mf1:.1f}%",
              title_fontsize=8, fontsize=8, framealpha=0.75, markerscale=0.9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])


# ── main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--user",          required=True,
                   help="Target user ID (e.g. 2 or 14)")
    p.add_argument("--baseline_dir",  default="final_logs/job_baselinePlot_")
    p.add_argument("--perso_dir",     default=None,
                   help="Personalized model dir (auto-detects job_mainPerso-* if omitted)")
    p.add_argument("--emb_file",      default=None,
                   help="FM .npz (inferred from perso config if omitted)")
    p.add_argument("--repr",          choices=["latent", "logits"], default="latent",
                   help="Representation for cols 1 & 2 (col 3 always latent z_perso)")
    p.add_argument("--dataset",       default="wesad")
    p.add_argument("--win",           type=int, default=60)
    p.add_argument("--hop",           type=int, default=3)
    p.add_argument("--ctxt",          type=int, default=120)
    p.add_argument("--batch_size",    type=int, default=256)
    p.add_argument("--proj",          choices=["umap", "tsne", "pca"], default="umap")
    p.add_argument("--umap_neighbors",type=int, default=15)
    p.add_argument("--umap_min_dist", type=float, default=0.1)
    p.add_argument("--tsne_perplexity", type=float, default=30.0)
    p.add_argument("--out_dir",       default="plots")
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target = str(args.user)

    # ── auto-detect perso_dir ─────────────────────────────────────────────────
    if args.perso_dir is None:
        candidates = sorted(Path("final_logs").glob("job_mainPerso-*"))
        sub_dirs   = [d for c in candidates for d in sorted(c.iterdir())
                      if d.is_dir() and (d / f"model_{target}.pth").exists()]
        assert sub_dirs, f"No job_mainPerso-* subdir with model_{target}.pth found"
        args.perso_dir = str(sub_dirs[0])
        print(f"Auto-detected perso_dir: {args.perso_dir}")

    # ── configs ───────────────────────────────────────────────────────────────
    with open(Path(args.baseline_dir) / "config.json") as f:
        base_cfg = json.load(f)
    with open(Path(args.perso_dir) / "config.json") as f:
        perso_cfg = json.load(f)

    emb_file = args.emb_file or perso_cfg.get("emb_file")
    assert emb_file and Path(emb_file).exists(), f"FM embedding not found: {emb_file}"

    # ── full dataset ──────────────────────────────────────────────────────────
    print("Loading dataset...")
    df = dataset_loading(args.dataset, args.win, args.hop, args.ctxt)
    ds = SupervisedDataset(df, base_cfg["label"], base_cfg["n_class"],
                           modalities=base_cfg["modalities"], downsample=True)
    user_arr = ds.user    # (N,) str
    labels   = ds.label   # (N,) int

    # ── FM embeddings ─────────────────────────────────────────────────────────
    print(f"Loading FM embeddings: {emb_file}")
    npz      = np.load(emb_file, allow_pickle=True)
    emb_flat = npz["embeddings"].reshape(len(npz["embeddings"]), -1)   # (N, C*D)
    assert len(emb_flat) == len(ds), \
        f"Embedding count {len(emb_flat)} != dataset size {len(ds)}"

    # ── panel 1: non-personalized ─────────────────────────────────────────────
    base_ckpt = Path(args.baseline_dir) / f"model_{target}.pth"
    assert base_ckpt.exists(), f"Checkpoint not found: {base_ckpt}"
    baseline  = build_baseline(base_cfg)
    baseline.load_state_dict(torch.load(base_ckpt, map_location=device))
    baseline  = baseline.to(device)
    print("Extracting baseline representations...")
    z1, preds1, labels1 = extract_baseline(baseline, ds, device,
                                            mode=args.repr, batch_size=args.batch_size)

    # ── panel 2: FM ───────────────────────────────────────────────────────────
    print("Computing FM representations...")
    z2, preds2 = fm_representations(emb_flat, labels, user_arr, target, mode=args.repr)

    # ── panel 3: personalized ─────────────────────────────────────────────────
    perso_ckpt = Path(args.perso_dir) / f"model_{target}.pth"
    assert perso_ckpt.exists(), f"Checkpoint not found: {perso_ckpt}"

    ds.embedding = emb_flat
    train_mask   = user_arr != target
    iso = PostProcessor(emb_flat[train_mask], max_D=perso_cfg.get("max_d", 0))
    iso.fit()
    print("Assigning retrieval context (all users)...")
    assign_retrieval_context(ds, iso, perso_cfg["K"],
                             perso_cfg.get("sampling_fn", "topk"), device)

    context_dim = ds.context.shape[-1]
    perso       = build_perso(perso_cfg, context_dim)
    perso.load_state_dict(torch.load(perso_ckpt, map_location=device))
    perso       = perso.to(device)
    print("Extracting personalized representations...")
    z3, preds3, labels3 = extract_perso(perso, ds, device, batch_size=args.batch_size)

    # labels from all three extractions should agree; use labels as ground truth
    assert np.array_equal(labels1, labels), "label mismatch baseline"
    assert np.array_equal(labels3, labels), "label mismatch perso"

    target_mask = user_arr == target

    # ── projector factory ─────────────────────────────────────────────────────
    def make_reducer():
        if args.proj == "umap":
            return umap.UMAP(n_neighbors=args.umap_neighbors,
                             min_dist=args.umap_min_dist,
                             random_state=42, verbose=False)
        elif args.proj == "tsne":
            return TSNE(n_components=2, perplexity=args.tsne_perplexity,
                        random_state=42, n_jobs=-1)
        else:  # pca
            return PCA(n_components=2, random_state=42)

    zs    = [z1,     z2,     z3    ]
    predss= [preds1, preds2, preds3]
    col_titles = [
        f"(1) Non-personalized\n[{args.repr}]",
        f"(2) Foundation model\n[{args.repr}]",
        "(3) Personalized\n[latent z_perso]",
    ]

    # ── figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    fig.suptitle(
        f"Representation spaces — target user {target} (★)  "
        f"repr: {args.repr}  proj: {args.proj}",
        fontsize=13, fontweight="bold",
    )

    print(f"{args.proj.upper()} projections (9 fits)...")
    # row 0 — coloured by label
    for ax, z, title in zip(axes[0], zs, col_titles):
        proj = make_reducer().fit_transform(z)
        scatter_by_label(ax, proj, labels, user_arr, target, title)

    # row 1 — coloured by user
    for ax, z, title in zip(axes[1], zs, col_titles):
        proj = make_reducer().fit_transform(z)
        scatter_by_user(ax, proj, user_arr, target, title)

    # row 2 — correctness (target user only highlighted)
    for ax, z, preds, title in zip(axes[2], zs, predss, col_titles):
        proj = make_reducer().fit_transform(z)
        scatter_by_correctness(ax, proj, labels, preds, user_arr, target, title)

    # row labels
    axes[0, 0].set_ylabel("by class label", fontsize=10, labelpad=6)
    axes[1, 0].set_ylabel("by user",        fontsize=10, labelpad=6)
    axes[2, 0].set_ylabel("correctness",    fontsize=10, labelpad=6)

    shared_legend = [
        Line2D([0], [0], marker="o", color="gray", alpha=0.5,
               markersize=5, linewidth=0, label="Other users"),
        Line2D([0], [0], marker="*", color="gray", alpha=0.9,
               markersize=11, markeredgecolor="black", linewidth=0,
               label=f"User {target} (target)"),
    ]
    fig.legend(handles=shared_legend, loc="lower center", ncol=2,
               fontsize=9, framealpha=0.85, bbox_to_anchor=(0.5, -0.01))

    plt.tight_layout(rect=[0, 0.03, 1, 1])

    Path(args.out_dir).mkdir(exist_ok=True)
    out = Path(args.out_dir) / f"teaser_u{target}_{args.repr}_{args.proj}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
