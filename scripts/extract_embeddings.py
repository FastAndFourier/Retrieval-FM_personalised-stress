"""
Extract embeddings of shape (N, C, D) from MOMENT, Chronos, or HuBERT.
C = number of modalities (kept separate), D = model embedding dim.

Per-user strided sampling splits data into:
  gallery  – used for extraction (n_per_user samples per user)
  query    – unused remainder, used for retrieval evaluation

Retrieval ratio: for each query, rank gallery by dot-product similarity,
report fraction of top-K neighbours sharing the same class label.
Evaluated intra-user (same user gallery only) and inter-user (full gallery).

Usage:
    python scripts/extract_embeddings.py --model moment --dataset wesad --out embeddings/wesad_moment.npz
    python scripts/extract_embeddings.py --model moment --dataset wesad --n_per_user 200 --K 10 --out embeddings/wesad_moment.npz
"""

import sys
sys.path.append(".")

import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from tqdm import tqdm

from load_dataset import dataset_loading, SupervisedDataset


MODALITIES = ["eda", "bvp", "temp", "acc_x", "acc_y", "acc_z"]
MOMENT_LEN = 512
REF_SR     = 4
HUBERT_SR  = 100


# ---------------------------------------------------------------------------
# Per-user gallery / query split
# ---------------------------------------------------------------------------

def split_per_user(ds, n_per_user):
    """
    Returns (gallery_idx, query_idx) as 1-D numpy arrays.
    Gallery: strided sample of up to n_per_user indices per user.
    Query  : remaining indices not selected for gallery.
    """
    gallery, query = [], []
    for u in np.unique(ds.user):
        user_idx = np.where(ds.user == u)[0]
        stride   = max(1, len(user_idx) // n_per_user)
        g_idx    = user_idx[::stride][:n_per_user]
        q_idx    = np.setdiff1d(user_idx, g_idx)
        gallery.append(g_idx)
        query.append(q_idx)
    return np.concatenate(gallery), np.concatenate(query)


# ---------------------------------------------------------------------------
# Model loaders
# ---------------------------------------------------------------------------

def load_moment(device):
    from momentfm import MOMENTPipeline
    model = MOMENTPipeline.from_pretrained(
        "AutonLab/MOMENT-1-base",
        model_kwargs={"task_name": "embedding"},
    ).to(device)
    model.init()
    model.eval()
    return model


def load_chronos(device):
    from chronos import Chronos2Pipeline
    return Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)


def load_hubert(device):
    from transformers import HubertModel
    model = HubertModel.from_pretrained("facebook/hubert-base-ls960").to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Embedding extractors  →  (N, C, D)
# ---------------------------------------------------------------------------

def _batch_data(ds, idx, modalities):
    """Stack selected indices into (B, C, T)."""
    return np.stack(
        [np.stack([ds.data[c][i] for c in modalities], axis=0) for i in idx]
    )


def extract_moment(ds, idx, model, device, modalities, batch_size=16):
    all_emb = []
    for start in tqdm(range(0, len(idx), batch_size), desc="MOMENT", leave=False):
        batch_idx = idx[start : start + batch_size]
        x = torch.tensor(_batch_data(ds, batch_idx, modalities), dtype=torch.float32)
        x = F.interpolate(x, size=MOMENT_LEN, mode="linear", align_corners=False).to(device)
        with torch.no_grad():
            emb = model.forward(x_enc=x, reduction="none").embeddings  # (B, C, P, D)
        all_emb.append(emb.mean(dim=2).cpu().numpy())                   # (B, C, D)
    return np.concatenate(all_emb, axis=0)


def extract_chronos(ds, idx, pipeline, modalities, batch_size=256):
    T = next(iter(ds.data.values())).shape[-1]
    all_emb = []
    for start in tqdm(range(0, len(idx), batch_size), desc="Chronos", leave=False):
        batch_idx = idx[start : start + batch_size]
        x = _batch_data(ds, batch_idx, modalities)                      # (B, C, T)
        raw = np.array(pipeline.embed(x, context_length=T)[0])         # (B, C, T', D)
        all_emb.append(raw.mean(axis=-2))                               # (B, C, D)
    return np.concatenate(all_emb, axis=0)


def extract_hubert(ds, idx, model, device, modalities, batch_size=32):
    T_src = next(iter(ds.data.values())).shape[-1]
    T_hub = int(T_src * HUBERT_SR / REF_SR)
    all_emb = []
    for start in tqdm(range(0, len(idx), batch_size), desc="HuBERT", leave=False):
        batch_idx = idx[start : start + batch_size]
        x = _batch_data(ds, batch_idx, modalities)                      # (B, C, T)
        chan_embs = []
        for c in range(len(modalities)):
            sig = torch.tensor(x[:, c, :], dtype=torch.float32)
            sig = F.interpolate(
                sig.unsqueeze(1), size=T_hub, mode="linear", align_corners=False
            ).squeeze(1).to(device)
            with torch.no_grad():
                emb_c = model(sig).last_hidden_state.mean(dim=1)        # (B, D)
            chan_embs.append(emb_c.cpu())
        all_emb.append(torch.stack(chan_embs, dim=1).numpy())           # (B, C, D)
    return np.concatenate(all_emb, axis=0)


# ---------------------------------------------------------------------------
# AbTT helpers
# ---------------------------------------------------------------------------

def fit_abtt(X, D):
    """Fit AbTT on X. Returns (X_iso, mean, V) where V are the removed components."""
    mean = X.mean(axis=0)
    X_c  = X - mean
    V    = PCA(n_components=D).fit(X_c).components_    # (D, d)
    X_iso = X_c - (X_c @ V.T) @ V
    return X_iso, mean, V


def apply_abtt(X, mean, V):
    X_c = X - mean
    return X_c - (X_c @ V.T) @ V


def participation_ratio(ev):
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def effective_dim(X):
    ev = PCA().fit(X - X.mean(axis=0)).explained_variance_
    prs = [participation_ratio(ev[d:]) for d in range(len(ev))]
    return int(np.argmax(prs))


# ---------------------------------------------------------------------------
# Retrieval evaluation
# ---------------------------------------------------------------------------

def retrieval_ratio(X_q, X_g, y_q, y_g, users_q, users_g, K=10, intra=False, desc=""):
    """
    For each query, rank gallery by dot-product (cosine after L2-norm).
    Returns (class_match_ratio, avg_top_k_similarity).
    """
    X_q = X_q / (np.linalg.norm(X_q, axis=1, keepdims=True) + 1e-8)
    X_g = X_g / (np.linalg.norm(X_g, axis=1, keepdims=True) + 1e-8)

    ratios, similarities = [], []
    for i in tqdm(range(len(X_q)), desc=desc, leave=False):
        mask = (users_g == users_q[i]) if intra else np.ones(len(X_g), dtype=bool)
        cands = X_g[mask]
        if len(cands) == 0:
            continue
        sims    = X_q[i] @ cands.T
        top_k   = min(K, len(sims))
        top_idx = np.argpartition(sims, -top_k)[-top_k:]
        ratios.append(np.mean(y_g[mask][top_idx] == y_q[i]))
        similarities.append(np.mean(sims[top_idx]))

    return float(np.mean(ratios)), float(np.mean(similarities))


def evaluate_retrieval(gallery_emb, query_emb, gallery_labels, query_labels,
                       gallery_users, query_users, K=10):
    """
    Returns dict with retrieval ratios for raw and AbTT-processed embeddings.
    AbTT is fit on gallery, then applied to query (no leakage).
    """
    # flatten (N, C, D) → (N, C*D)
    X_g = gallery_emb.reshape(len(gallery_emb), -1).astype(np.float32)
    X_q = query_emb.reshape(len(query_emb), -1).astype(np.float32)

    d_eff = effective_dim(X_g)
    print(f"  Effective dim: {d_eff}")

    X_g_iso, mean, V = fit_abtt(X_g, d_eff)
    X_q_iso           = apply_abtt(X_q, mean, V)

    results = {}
    for tag, Xg, Xq in [("raw", X_g, X_q), ("abtt", X_g_iso, X_q_iso)]:
        #for intra in [True, False]:
        intra = True
        scope = "intra" if intra else "inter"
        
        r, sim = retrieval_ratio(Xq, Xg, query_labels, gallery_labels,
                                 query_users, gallery_users, K=K, intra=intra,
                                 desc=f"{tag} {scope}")
        results[f"{tag}_{scope}_ratio"] = r
        results[f"{tag}_{scope}_sim"]   = sim
        print(f"  {tag:4s}  {scope:5s}  top-{K} ratio: {r:.3f}  sim: {sim:.3f}")

    return results, d_eff


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",   choices=["moment", "chronos", "hubert"], required=True)
    p.add_argument("--dataset", choices=["wesad", "kemocon"], default="wesad")
    p.add_argument("--label",   default="stress")
    p.add_argument("--n_class", type=int, default=3)
    p.add_argument("--modalities", nargs="+", default=MODALITIES)
    p.add_argument("--win",    type=lambda x: int(x) if float(x) == int(float(x)) else float(x), default=60)
    p.add_argument("--hop",    type=lambda x: int(x) if float(x) == int(float(x)) else float(x), default=3)
    p.add_argument("--ctxt",   type=float, default=120)
    p.add_argument("--n_per_user", type=int, default=500,
                   help="Gallery size per user (remainder becomes query set)")
    p.add_argument("--K", type=int, default=10,
                   help="Top-K neighbours for retrieval ratio")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--out", required=True, help="Output .npz path")
    p.add_argument("--device", default=None)
    p.add_argument("--recompute", action="store_true",
                   help="Force re-extraction even if --out already exists")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Load embeddings ───────────────────────────────────────────────────────
    if os.path.exists(args.out) and not args.recompute:
        print(f"Loading {args.out}")
        saved      = np.load(args.out, allow_pickle=True)
        embeddings = saved["embeddings"]   # (N, C, D)
        labels     = saved["labels"]       # (N,)
        users      = saved["users"]        # (N,)
    else:
        device = args.device or (
            "mps"  if torch.backends.mps.is_available() else
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(f"Device: {device}")
        print(f"Loading {args.dataset} (win={args.win}, hop={args.hop}, ctxt={args.ctxt})")
        df = dataset_loading(args.dataset, args.win, args.hop, args.ctxt)
        ds = SupervisedDataset(df, args.label, args.n_class,
                               modalities=args.modalities, downsample=True)
        print(f"Total samples: {len(ds)}")

        bs = args.batch_size or {"moment": 16, "chronos": 256, "hubert": 32}[args.model]
        if args.model == "moment":
            model = load_moment(device)
            embeddings = extract_moment(ds, np.arange(len(ds)), model, device, args.modalities, bs)
        elif args.model == "chronos":
            pipeline = load_chronos(device)
            embeddings = extract_chronos(ds, np.arange(len(ds)), pipeline, args.modalities, bs)
        elif args.model == "hubert":
            model = load_hubert(device)
            embeddings = extract_hubert(ds, np.arange(len(ds)), model, device, args.modalities, bs)

        labels = ds.label
        users  = ds.user

        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        np.savez(args.out,
                 embeddings=embeddings,
                 labels=labels,
                 users=users,
                 modalities=np.array(args.modalities))
        print(f"Saved → {args.out}")

    print(f"Embeddings: {embeddings.shape}")  # (N, C, D)

    # ── Gallery / query split ─────────────────────────────────────────────────
    # Reuse split_per_user on a lightweight proxy with .user and .label attrs
    class _DS:
        pass
    proxy = _DS()
    proxy.user  = users
    proxy.label = labels

    gallery_idx, query_idx = split_per_user(proxy, args.n_per_user)
    print(f"Gallery: {len(gallery_idx)}  Query: {len(query_idx)}")

    gallery_emb    = embeddings[gallery_idx]
    query_emb      = embeddings[query_idx]
    gallery_labels = labels[gallery_idx]
    query_labels   = labels[query_idx]
    gallery_users  = users[gallery_idx]
    query_users    = users[query_idx]

    # ── Retrieval evaluation ──────────────────────────────────────────────────
    print(f"\nRetrieval (K={args.K}):")
    retrieval_results, d_eff = evaluate_retrieval(
        gallery_emb, query_emb,
        gallery_labels, query_labels,
        gallery_users, query_users,
        K=args.K,
    )
    print(f"\nEffective dim: {d_eff}")


if __name__ == "__main__":
    main()
