"""
Performance curve: personalized model vs temporal cold-start, over temporal position.

For each user × seed:
  - cold-start model: causal context (train + past test samples), evaluated per-sample
  - personalized model: full LOSO context (self-retrieval from all test samples)
  Predictions are bucketed into N_BINS temporal bins → MF1 per bin.

Curves averaged across all users and seeds; shaded band = ±1 std across users.

Usage:
    python scripts/plot_coldstart_vs_perso.py \
        --perso_dir    final_logs/job_mainPerso-Moment \
        --coldstart_dir final_logs/job_coldstart-Moment \
        --emb_file     embeddings/wesad_stress_moment.npz \
        --out_dir      plots
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import scienceplots  # noqa: F401
plt.style.use(["science", "no-latex"])

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from load_dataset import SupervisedDataset, dataset_loading
from main_fm_set import assign_retrieval_context, assign_temporal_cold_start_context
from model.baseline import CNNEncoder, TransformerEncoder, EnsembleSupervisedNet
from model.personalized_net import (LightweightSetTransformer,
                                    PersonalizedEncoderSAFiLM)
from model.utils import PostProcessor

N_BINS = 20


# ── model builder ─────────────────────────────────────────────────────────────

def build_perso(cfg, context_dim):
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
    enc = PersonalizedEncoderSAFiLM(
        sample_encoder=sample_enc, user_encoder=user_enc,
        user_emb_dim=cfg["user_hidden_dim"], hidden_dim=cfg["hidden_dim"],
        d_model=cfg["d_model"], n_heads=cfg["n_heads_decoder"],
        n_blocks=cfg["n_block_decoder"], dropout=cfg["p_perso"],
        alpha=cfg["alpha"], stop_gradient=cfg.get("stop_gradient", False),
    )
    return EnsembleSupervisedNet(
        encoder=enc, output_dim=cfg["n_class"], dropout=cfg["p_head"],
        weighting_mode=cfg.get("weighting_mode", "perso_only"),
    )


# ── inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(model, dataset, device, batch_size=128):
    model.eval()
    pe_max     = model.encoder.sample_encoder.pe.pe.shape[1]
    batch_size = min(batch_size, pe_max - 1)
    preds, labels = [], []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for data, ctx, _u, lbl in loader:
        out = model(ctx.to(device), **{k: v.to(device) for k, v in data.items()})
        preds.append(out["pred"].argmax(1).cpu().numpy())
        labels.append(lbl.numpy())
    return np.concatenate(preds), np.concatenate(labels)


# ── binned MF1 ────────────────────────────────────────────────────────────────

def binned_mf1(preds, labels, n_bins):
    N      = len(preds)
    edges  = np.linspace(0, N, n_bins + 1).astype(int)
    mf1s   = []
    for b in range(n_bins):
        sl = slice(edges[b], edges[b + 1])
        if edges[b + 1] <= edges[b]:
            mf1s.append(np.nan)
        else:
            mf1s.append(f1_score(labels[sl], preds[sl],
                                  average="macro", zero_division=0))
    return np.array(mf1s)


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--perso_dir",     default="final_logs/job_mainPerso-Moment")
    p.add_argument("--coldstart_dir", default="final_logs/job_coldstart-Moment")
    p.add_argument("--emb_file",      default="embeddings/wesad_stress_moment.npz")
    p.add_argument("--dataset",       default="wesad")
    p.add_argument("--win",           type=int, default=60)
    p.add_argument("--hop",           type=int, default=3)
    p.add_argument("--ctxt",          type=int, default=120)
    p.add_argument("--batch_size",    type=int, default=128)
    p.add_argument("--n_bins",        type=int, default=N_BINS)
    p.add_argument("--out_dir",       default="plots")
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading dataset + embeddings...")
    df       = dataset_loading(args.dataset, args.win, args.hop, args.ctxt)
    npz      = np.load(args.emb_file, allow_pickle=True)
    emb_full = npz["embeddings"].reshape(len(npz["embeddings"]), -1)
    users_emb = npz["users"].astype(str)

    # pair seed dirs across both jobs (match by seed suffix)
    def seed_dirs(job_dir):
        return {d.name.split("_")[-1]: d
                for d in sorted(Path(job_dir).iterdir())
                if d.is_dir() and (d / "config.json").exists()}

    perso_seeds = seed_dirs(args.perso_dir)
    cs_seeds    = seed_dirs(args.coldstart_dir)
    common      = sorted(set(perso_seeds) & set(cs_seeds))
    print(f"Common seeds: {common}")

    # per-user MF1 curves: {model: list of (N_BINS,) arrays}
    all_perso, all_cs = [], []

    for seed in common:
        pdir = perso_seeds[seed]
        cdir = cs_seeds[seed]
        with open(pdir / "config.json") as f: pcfg = json.load(f)
        with open(cdir / "config.json") as f: ccfg = json.load(f)

        users = sorted(
            {p.stem.split("_")[1] for p in pdir.glob("model_*.pth")} &
            {p.stem.split("_")[1] for p in cdir.glob("model_*.pth")}
        )
        print(f"  seed {seed}: {len(users)} users")

        for user in tqdm(users, desc=f"  seed {seed}", leave=False):
            test_mask  = users_emb == user
            train_mask = ~test_mask

            df_test   = df[df["user"] == user]
            ds_test_p = SupervisedDataset(df_test, pcfg["label"], pcfg["n_class"],
                                          modalities=pcfg["modalities"], downsample=True)
            ds_test_c = SupervisedDataset(df_test, ccfg["label"], ccfg["n_class"],
                                          modalities=ccfg["modalities"], downsample=True)

            iso = PostProcessor(emb_full[train_mask], max_D=pcfg.get("max_d", 0))
            iso.fit()
            train_iso = iso.transform(emb_full[train_mask])
            test_iso  = iso.transform(emb_full[test_mask])

            # ── personalized: self-retrieval context ─────────────────────────
            ds_test_p.embedding = emb_full[test_mask]
            assign_retrieval_context(ds_test_p, iso, pcfg["K"],
                                     pcfg.get("sampling_fn", "topk"), device)
            model_p = build_perso(pcfg, ds_test_p.context.shape[-1])
            model_p.load_state_dict(torch.load(pdir / f"model_{user}.pth",
                                               map_location=device))
            preds_p, labels = predict(model_p.to(device), ds_test_p,
                                      device, args.batch_size)
            all_perso.append(binned_mf1(preds_p, labels, args.n_bins))

            # ── cold-start: causal temporal context ──────────────────────────
            ds_test_c.embedding = emb_full[test_mask]
            assign_temporal_cold_start_context(ds_test_c, test_iso, train_iso,
                                               ccfg["K"])
            model_c = build_perso(ccfg, ds_test_c.context.shape[-1])
            model_c.load_state_dict(torch.load(cdir / f"model_{user}.pth",
                                               map_location=device))
            preds_c, _ = predict(model_c.to(device), ds_test_c,
                                 device, args.batch_size)
            all_cs.append(binned_mf1(preds_c, labels, args.n_bins))

    all_perso = np.array(all_perso)   # (n_users*n_seeds, N_BINS)
    all_cs    = np.array(all_cs)

    # ── plot ──────────────────────────────────────────────────────────────────
    x       = np.linspace(0, 1, args.n_bins)
    m_p     = np.nanmean(all_perso, axis=0)
    s_p     = np.nanstd(all_perso,  axis=0)
    m_c     = np.nanmean(all_cs,    axis=0)
    s_c     = np.nanstd(all_cs,     axis=0)

    fig, ax = plt.subplots(figsize=(6, 4))

    for m, s, label, color in [
        (m_p, s_p, "Personalized",      "#4C72B0"),
        (m_c, s_c, "Temporal cold-start", "#DD8452"),
    ]:
        ax.plot(x, m * 100, lw=2, label=label, color=color)
        ax.fill_between(x, (m - s) * 100, (m + s) * 100,
                        alpha=0.15, color=color)

    ax.set_xlabel("Temporal position", fontsize=14)
    ax.set_ylabel("Macro F1 (%)", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=13, frameon=False)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    Path(args.out_dir).mkdir(exist_ok=True)
    out = Path(args.out_dir) / "coldstart_vs_perso.png"
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
