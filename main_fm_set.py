"""
LOSO personalized classification with set-based user embeddings.
Foundation model (MOMENT / Chronos / HuBERT) produces per-sample embeddings
which are retrieved intra-user and fed to a LightweightSetTransformer user encoder.

Precomputed embeddings (from scripts/extract_embeddings.py) are loaded when
--emb_file is provided, skipping FM inference entirely.

Usage:
    # with precomputed embeddings
    python main_fm_set.py --model moment --emb_file embeddings/wesad_stress_moment.npz

    # extract on the fly
    python main_fm_set.py --model hubert --dataset wesad
"""

import sys
import argparse
import json
import logging
import os
import random
from copy import deepcopy
from time import time
from tqdm import tqdm

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

from load_dataset import SupervisedDataset, dataset_loading
from model.baseline import (CNNEncoder, EnsembleSupervisedNet,
                             TransformerEncoder, PersonalizedSupervisedNet)
from model.personalized_net import (EnsembleTrainer, PersonalizedTrainer,
                                    LightweightSetTransformer,
                                    MeanPoolUserEncoder,
                                    PersonalizedEncoderConcat,
                                    PersonalizedEncoderFilm,
                                    PersonalizedEncoderSAFiLM, SetExtractor,
                                    _topk_search)
from model.utils import PostProcessor, extract_user_embedding
from model.vae import train_vae_and_embed
from umap import UMAP
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _TeeStream:
    """Write to multiple streams simultaneously and flush immediately."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()
    def fileno(self):
        return self.streams[0].fileno()


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_fm(model_type: str, device: str):
    if model_type == "moment":
        from momentfm import MOMENTPipeline
        fm = MOMENTPipeline.from_pretrained(
            "AutonLab/MOMENT-1-base",
            model_kwargs={"task_name": "embedding"}
        ).to(device)
        fm.init()
    elif model_type == "chronos":
        from chronos import Chronos2Pipeline
        fm = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)
    elif model_type == "hubert":
        from transformers import HubertModel
        fm = HubertModel.from_pretrained("facebook/hubert-base-ls960").to(device)
        fm.eval()
    return fm


def assign_retrieval_context(dataset, iso_processor, K, sampling_fn, device, force_cpu=False):
    """
    For each sample, retrieve K nearest neighbours from the same user
    (in isotropic embedding space) and store as dataset.context (N, K, D).
    Context stores the iso embeddings (same space used for retrieval).
    """
    emb       = iso_processor.transform(dataset.embedding)   # (N, D) iso
    extractor = SetExtractor(dataset, K=K, device=device)
    D         = emb.shape[-1]
    dataset.context = np.zeros((len(dataset), K, D))

    for u in tqdm(np.unique(dataset.user), desc="Extracting retrieval set"):
        idx_user = np.where(dataset.user == u)[0]
        emb_user = emb[idx_user]                             # (N_u, D)

        if sampling_fn == "topk":
            _, idx = extractor.topk_sampling(emb_user, emb_user, force_cpu=force_cpu)
        elif sampling_fn == "diversity":
            _, idx = extractor.diverse_retrieval(emb_user, emb_user)

        dataset.context[idx_user] = emb_user[idx]           # (N_u, K, D)


def assign_temporal_cold_start_context(dataset_test, test_iso, train_iso, K):
    """
    Causal cold-start context for test users.
    For sample i, retrieval pool = all train samples + test samples [0, i-1].
    Assumes dataset_test is in temporal order.
    Always uses numpy (single-query per sample — GPU FAISS overhead not worth it).
    """
    N       = len(dataset_test)
    N_train = len(train_iso)
    D       = train_iso.shape[-1]
    dataset_test.context = np.zeros((N, K, D))

    # pre-normalize once — avoid O(N²) re-normalization inside the loop
    train_norm = normalize(train_iso, axis=1, norm='l2').astype('float32')
    test_norm  = normalize(test_iso,  axis=1, norm='l2').astype('float32')
    full_pool      = np.concatenate([train_iso,  test_iso],  axis=0)
    full_pool_norm = np.concatenate([train_norm, test_norm], axis=0)

    for i in range(N):
        pool_size  = N_train + i            # train + test[0..i-1]
        query_norm = test_norm[i:i+1]
        k_actual   = min(K, pool_size)
        _, idx     = _topk_search(query_norm, full_pool_norm[:pool_size], k_actual, force_cpu=True)

        retrieved = full_pool[:pool_size][idx[0]]
        if k_actual < K:
            retrieved = np.concatenate(
                [retrieved, np.tile(retrieved[-1:], (K - k_actual, 1))], axis=0
            )
        dataset_test.context[i] = retrieved


def assign_pool_context(dataset, query_iso_emb, pool_iso_emb, K):
    """
    Retrieve K nearest neighbours from pool_iso_emb for each sample in dataset.
    Query and pool are assumed disjoint — no self-exclusion.
    Covers both cold-start (pool = train users) and cross-dataset (pool = external embs).
    """
    query_norm = normalize(query_iso_emb, axis=1, norm='l2').astype('float32')
    pool_norm  = normalize(pool_iso_emb,  axis=1, norm='l2').astype('float32')
    _, indices = _topk_search(query_norm, pool_norm, K)
    dataset.context = pool_iso_emb[indices]  # (N, K, D)


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()

    # data
    p.add_argument("--dataset",    choices=["wesad", "kemocon"], default="wesad")
    p.add_argument("--label",      default="stress")
    p.add_argument("--n_class",    type=int, default=3)
    p.add_argument("--modalities", nargs="+", default=["eda", "bvp", "temp"])
    p.add_argument("--win",        type=int, default=60)
    p.add_argument("--hop",        type=int, default=3)
    p.add_argument("--noise",      action="store_true")
    p.add_argument("--subject",    nargs="+", default=None)

    # foundation model
    p.add_argument("--model",        choices=["moment", "chronos", "hubert", "vae"], required=True)
    p.add_argument("--emb_file",     default=None,
                   help="Path to precomputed .npz (skips FM inference)")
    p.add_argument("--channel_pool", choices=["concat", "mean"], default="concat",
                   help="How to aggregate channel embeddings: concat→(C*D,) or mean→(D,)")
    p.add_argument("--device",       default=None)

    # retrieval
    p.add_argument("--K",           type=int, default=16)
    p.add_argument("--max_d",       type=int, default=7,
                   help="Components removed by isotropic post-processing")
    p.add_argument("--auto_max_d",  action="store_true",
                   help="Auto-select max_d via effective dim (participation ratio argmax)")
    p.add_argument("--sampling_fn", choices=["topk", "diversity"], default="topk")
    p.add_argument("--cold_start",          action="store_true",
                   help="Pool cold start for test: retrieve from all train users")
    p.add_argument("--temporal_cold_start", action="store_true",
                   help="Temporal cold start for test: retrieve from train + causally earlier test samples")
    p.add_argument("--retrieval_emb_file", default=None,
                   help="Path to external .npz embeddings used as retrieval pool "
                        "(cross-dataset retrieval; overrides cold_start for test)")

    # model architecture
    p.add_argument("--d_model",          type=int, default=128)
    p.add_argument("--n_layers",         type=int, default=6)
    p.add_argument("--n_head",           type=int, default=4)
    p.add_argument("--n_block",          type=int, default=1)
    p.add_argument("--n_filt",           type=int, default=64)
    p.add_argument("--user_hidden_dim",  type=int, default=128)
    p.add_argument("--hidden_dim",       type=int, default=64)
    p.add_argument("--user_encoder",     choices=["set_transformer", "mean_pool"],
                   default="set_transformer",
                   help="User encoder: set_transformer (LightweightSetTransformer) or mean_pool")
    p.add_argument("--num_latent",       type=int, default=4)
    p.add_argument("--n_head_perceiver", type=int, default=4)
    p.add_argument("--n_heads_decoder",  type=int, default=4)
    p.add_argument("--n_block_decoder",  type=int, default=2)
    p.add_argument("--alpha",            type=float, default=0.5)
    p.add_argument("--perso_arch",       choices=["concat", "film", "film_sa"], default="film_sa",
                   help="Personalized encoder: concat | film (FiLM on pooled) | film_sa (FiLM + self-attention)")
    

    # dropout
    p.add_argument("--p_encoder", type=float, default=0.1)
    p.add_argument("--p_transf",  type=float, default=0.1)
    p.add_argument("--p_head",    type=float, default=0.2)
    p.add_argument("--p_pooling", type=float, default=0.15)
    p.add_argument("--p_perso",   type=float, default=0.1)

    # training
    p.add_argument("--epochs",        type=int,   default=30)
    p.add_argument("--lr",            type=float, default=1e-4)
    p.add_argument("--weight_decay",  type=float, default=0.01)
    p.add_argument("--batch_size",    type=int,   default=128)
    p.add_argument("--alpha_base",    type=float, default=1.0)
    p.add_argument("--alpha_perso",   type=float, default=1.0)
    p.add_argument("--weighting_mode", default="perso_only",
                   choices=["perso_only", "fixed", "learned", "sigmoid_concat"],
                   help="Prediction blending: perso_only (no blending), fixed lambda, "
                        "learned scalar, or sigmoid on cat(z_base, z_perso)")
    p.add_argument("--lambda_weight", type=float, default=0.5,
                   help="Base weight in blending; also init value for learned/sigmoid_concat")
    p.add_argument("--alpha_mixed",   type=float, default=0.,
                   help="Loss weight on blended prediction (0 disables blended loss)")
    p.add_argument("--ensemble", action="store_true", help="Train baseline and personalized branch jointly")
    p.add_argument("--progressive_alpha", action="store_true")
    p.add_argument("--ema_alpha",     action="store_true")
    p.add_argument("--ema_lambda",    type=float, default=0.95)
    p.add_argument("--alpha_warmup", type=float, default=0.5)
    p.add_argument("--stop_gradient",    action="store_true")
    p.add_argument("--use_scheduler", action="store_true", default=True)
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--save",          action="store_true")
    p.add_argument("--log_dir",       default="logs",
                   help="Directory for log files (created if missing)")
    p.add_argument("--run_name",      default="",
                   help="Prefix for log/perf/config file names")
    p.add_argument("--focal_loss",    action="store_true", help="Use Focal Loss instead of CrossEntropy")
    p.add_argument("--focal_gamma",   type=float, default=2.0)

    # VAE ablation
    p.add_argument("--vae_latent_dim",  type=int,   default=512)
    p.add_argument("--vae_epochs",      type=int,   default=100)
    p.add_argument("--vae_lr",          type=float, default=1e-3)
    p.add_argument("--vae_batch_size",  type=int,   default=128)
    p.add_argument("--vae_beta",        type=float, default=0.1)
    p.add_argument("--vae_channels",    type=int,   nargs="+", default=[32, 64, 128])

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    set_seed(args.seed)

    device = args.device or (
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Device: {device}")

    prefix = f"{args.run_name}_" if args.run_name else ""
    log_subdir = os.path.join(args.log_dir, f"{prefix}{args.model}_{args.seed}")

    logger = logging.getLogger("expe-logger")
    try:
        os.makedirs(log_subdir, exist_ok=True)
        log_path = os.path.join(log_subdir, "expe.log")
        logging.basicConfig(filename=log_path, level=logging.DEBUG)
        _log_out = open(os.path.join(log_subdir, "output.log"), "w", buffering=1)
        sys.stdout = _TeeStream(sys.__stdout__, _log_out)
        sys.stderr = _TeeStream(sys.__stderr__, _log_out)
    except OSError as e:
        log_subdir = "."
        logging.basicConfig(level=logging.DEBUG)
        print(f"[warn] file logging disabled ({e}), saving to cwd", flush=True)

    # Save config immediately so it exists even if training crashes
    with open(os.path.join(log_subdir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # ── Dataset ───────────────────────────────────────────────────────────────
    df = dataset_loading(args.dataset, args.win, args.hop, 120, noise=args.noise)
    ds_full = SupervisedDataset(df, args.label, args.n_class,
                                modalities=args.modalities, downsample=True)

    # ── Precomputed embeddings ─────────────────────────────────────────────────
    use_vae = (args.model == "vae")
    if use_vae:
        use_precomputed = False
        fm = None
    elif args.emb_file and os.path.exists(args.emb_file):
        print(f"Loading precomputed embeddings from {args.emb_file}")
        saved = np.load(args.emb_file, allow_pickle=True)
        emb_full = saved["embeddings"]                          # (N, C, D)
        if args.channel_pool == "concat":
            emb_full = emb_full.reshape(len(emb_full), -1)     # (N, C*D)
        else:
            emb_full = emb_full.mean(axis=1)                    # (N, D)
        print(f"Embedding shape: {emb_full.shape}")
        use_precomputed = True
    else:
        if args.emb_file:
            print(f"  {args.emb_file} not found — extracting on the fly")
        fm = load_fm(args.model, device)
        use_precomputed = False

    # ── Cross-dataset retrieval pool ──────────────────────────────────────────
    if args.retrieval_emb_file:
        print(f"Loading retrieval pool from {args.retrieval_emb_file}")
        ret_saved   = np.load(args.retrieval_emb_file, allow_pickle=True)
        retrieval_emb = ret_saved["embeddings"]                   # (M, C, D)
        if args.channel_pool == "concat":
            retrieval_emb = retrieval_emb.reshape(len(retrieval_emb), -1)
        else:
            retrieval_emb = retrieval_emb.mean(axis=1)
        print(f"Retrieval pool shape: {retrieval_emb.shape}")
    else:
        retrieval_emb = None

    loso_users = df["user"].unique() if args.subject is None else args.subject
    print(f"LOSO users: {loso_users}")

    acc, mf1, wf1 = [], [], []
    perf = {u: [] for u in loso_users}

    scheduler_params = {
        "warmup": False, "T_warmup": 8,
        "T_max": args.epochs, "eta_min": 1e-6
    }

    start = time()

    for idx_u, u in enumerate(loso_users):
        print("-" * 10 + f" User {u} ({idx_u+1}/{len(loso_users)}) " + "-" * 10)
        set_seed(args.seed)

        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()

        dataset_train = SupervisedDataset(df[df["user"] != u], args.label, args.n_class,
                                          modalities=args.modalities, downsample=True)
        dataset_test  = SupervisedDataset(df[df["user"] == u], args.label, args.n_class,
                                          modalities=args.modalities, downsample=True)

        def _print_dist(ds, name):
            print(f"{name} dataset N = {len(ds)}")
            print("Distribution =")
            uv, c = np.unique(ds.label, return_counts=True)
            for v, n in zip(uv, c):
                print(f"  {v} : {n*100/len(ds):.2f} %")
            print()

        _print_dist(dataset_train, "Train")
        _print_dist(dataset_test,  "Test")
        
        
        # ── Assign embeddings ─────────────────────────────────────────────────
        if use_vae:
            print("  Training VAE on train users…")
            train_emb, test_emb = train_vae_and_embed(
                dataset_train, dataset_test,
                modalities=args.modalities,
                latent_dim=args.vae_latent_dim,
                channels=tuple(args.vae_channels),
                epochs=args.vae_epochs,
                lr=args.vae_lr,
                batch_size=args.vae_batch_size,
                beta=args.vae_beta,
                device=device,
            )
            dataset_train.embedding = train_emb
            dataset_test.embedding  = test_emb

            umap = UMAP().fit(dataset_train.embedding)
            emb2d = umap.transform(np.concatenate((dataset_train.embedding, dataset_test.embedding)))
            label = np.concatenate((dataset_train.label, dataset_test.label))
            user = np.concatenate((dataset_train.user, dataset_test.user))

            _, ax = plt.subplots(1,2)
            for y in range(args.n_class):
                ax[0].scatter(emb2d[label==y, 0], emb2d[label==y, 1], alpha=0.5, s=15)
            for u in np.unique(user):
                ax[1].scatter(emb2d[user==u, 0], emb2d[user==u, 1], alpha=0.5, s=15)
            plt.show()
            

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for name, emb in [("train", train_emb), ("test", test_emb)]:
                print(f"  VAE emb [{name}] shape={emb.shape}  "
                      f"nan={np.isnan(emb).any()}  "
                      f"mean={emb.mean():.3f}  std={emb.std():.3f}  "
                      f"per-dim std (min/max): {emb.std(0).min():.3f}/{emb.std(0).max():.3f}")
        elif use_precomputed:
            dataset_train.embedding = emb_full[ds_full.user != u]
            dataset_test.embedding  = emb_full[ds_full.user == u]
        else:
            scaler = extract_user_embedding(
                dataset_train, args.model, fm, device,
                from_context=False, normalize=False,
                modalities=args.modalities, channel_pool=args.channel_pool
            )
            extract_user_embedding(
                dataset_test, args.model, fm, device,
                from_context=False, normalize=False, scaler=scaler,
                modalities=args.modalities, channel_pool=args.channel_pool
            )

        

        # ── Isotropic post-processing + retrieval context ─────────────────────
        max_d = None if args.auto_max_d else args.max_d
        if retrieval_emb is not None:
            # Fit on joint distribution so query and retrieval live in the same isotropic space
            joint_emb = np.concatenate([dataset_train.embedding, retrieval_emb], axis=0)
            iso_processor = PostProcessor(joint_emb, max_D=max_d)
        else:
            iso_processor = PostProcessor(dataset_train.embedding, max_D=max_d)
        iso_processor.fit()

        train_iso = iso_processor.transform(dataset_train.embedding)
        test_iso  = iso_processor.transform(dataset_test.embedding)

        if retrieval_emb is not None:
            pool_iso = iso_processor.transform(retrieval_emb)
            assign_pool_context(dataset_train, train_iso, pool_iso, args.K)
            assign_pool_context(dataset_test,  test_iso,  pool_iso, args.K)
        elif args.temporal_cold_start:
            assign_retrieval_context(dataset_train, iso_processor, args.K,
                                     args.sampling_fn, device, force_cpu=use_vae)
            assign_temporal_cold_start_context(dataset_test, test_iso, train_iso, args.K)
        elif args.cold_start:
            assign_retrieval_context(dataset_train, iso_processor, args.K,
                                     args.sampling_fn, device, force_cpu=use_vae)
            assign_pool_context(dataset_test, test_iso, train_iso, args.K)
        else:
            assign_retrieval_context(dataset_train, iso_processor, args.K,
                                     args.sampling_fn, device, force_cpu=use_vae)
            assign_retrieval_context(dataset_test,  iso_processor, args.K,
                                     args.sampling_fn, device, force_cpu=use_vae)
        
        

        # ── Model ─────────────────────────────────────────────────────────────
        ffn_dim = 4 * args.d_model

        encoder = CNNEncoder(
            modalities=args.modalities, n_block=args.n_block,
            n_filt=args.n_filt * 3, p_encoder=args.p_encoder,
            dim_fuse="feature", hidden_dim=args.d_model, max_len=1024
        )
        sample_encoder = TransformerEncoder(
            modalities=args.modalities, encoder=encoder,
            d_model=args.d_model, ffn_dim=ffn_dim, nhead=args.n_head,
            num_layers=args.n_layers, p_transf=args.p_transf, return_seq=True
        )
        context_dim = dataset_train.context.shape[-1]
        if args.user_encoder == "mean_pool":
            user_encoder = MeanPoolUserEncoder(
                input_dim=context_dim,
                output_dim=args.user_hidden_dim,
            )
        else:
            user_encoder = LightweightSetTransformer(
                input_dim=context_dim,
                output_dim=args.user_hidden_dim,
                num_seeds=args.num_latent,
                dropout=args.p_pooling,
                num_heads=args.n_head_perceiver,
            )
        if args.perso_arch == "film_sa":
            personalized_encoder = PersonalizedEncoderSAFiLM(
                sample_encoder=sample_encoder,
                user_encoder=user_encoder,
                user_emb_dim=args.user_hidden_dim,
                hidden_dim=args.hidden_dim,
                d_model=args.d_model,
                n_heads=args.n_heads_decoder,
                n_blocks=args.n_block_decoder,
                dropout=args.p_perso,
                alpha=args.alpha,
                stop_gradient=args.stop_gradient
            )
        elif args.perso_arch == "film":
            personalized_encoder = PersonalizedEncoderFilm(
                sample_encoder=sample_encoder,
                user_encoder=user_encoder,
                user_encoder_hidden_dim=args.user_hidden_dim,
                hidden_dim=args.hidden_dim,
                dropout=args.p_perso,
            )
        else:  # concat
            personalized_encoder = PersonalizedEncoderConcat(
                sample_encoder=sample_encoder,
                user_encoder=user_encoder,
                user_encoder_hidden_dim=args.user_hidden_dim,
                hidden_dim=args.hidden_dim,
                dropout=args.p_perso,
            )


        if args.ensemble:
            model = EnsembleSupervisedNet(
                encoder=personalized_encoder,
                output_dim=args.n_class,
                dropout=args.p_head,
                weighting_mode=args.weighting_mode,
                lambda_weight=args.lambda_weight,
            )

            trainer = EnsembleTrainer(model=model, device=device, path_save=log_subdir)
            trainer.fit(
                dataset_train, None, n_epochs=args.epochs, batch_size=args.batch_size,
                weight_decay=args.weight_decay, lr=args.lr,
                test_dataset=dataset_test, monitor_test=-1,
                user_loss=False, alpha_user_loss=0.0, p_aug=0.0,
                use_scheduler=args.use_scheduler, scheduler_params=scheduler_params,
                alpha_base=args.alpha_base, alpha_perso=args.alpha_perso, alpha_mixed=args.alpha_mixed,
                progressive_alpha=args.progressive_alpha, alpha_warmup=args.alpha_warmup,
                ema_alpha=args.ema_alpha, ema_lambda=args.ema_lambda,
                use_focal_loss=args.focal_loss, focal_gamma=args.focal_gamma
                
            )
        else:
            model = PersonalizedSupervisedNet(
                encoder=personalized_encoder,
                output_dim=args.n_class,
                dropout=args.p_head
            )

            trainer = PersonalizedTrainer(model, device, log_subdir)
            trainer.fit(
                dataset_train, None, n_epochs=args.epochs, batch_size=args.batch_size,
                weight_decay=args.weight_decay, lr=args.lr, 
                test_dataset=dataset_test, monitor_test=-1,
                user_loss=False, alpha_user_loss=0.0, p_aug=0.0,
                use_scheduler=args.use_scheduler, scheduler_params=scheduler_params,
                use_focal_loss=args.focal_loss, focal_gamma=args.focal_gamma
            )

        if args.save:
            trainer.save(f"model_{u}")

        target, pred = trainer.predict(dataset_test)

        a  = accuracy_score(target, pred)
        m1 = f1_score(target, pred, average="macro")
        w1 = f1_score(target, pred, average="weighted")

        print(f"Acc={a*100:.2f}  MacroF1={m1*100:.2f}  WF1={w1*100:.2f}")
        print(confusion_matrix(target, pred))

        logger.info(f"User {u}: Acc={a*100:.2f} MacroF1={m1*100:.2f} WF1={w1*100:.2f}")
        logger.info(confusion_matrix(target, pred))

        acc.append(a); mf1.append(m1); wf1.append(w1)
        perf[u] = [a, m1, w1]

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\nAcc        {np.mean(acc):.3f} ± {np.std(acc):.3f}")
    print(f"Macro F1   {np.mean(mf1):.3f} ± {np.std(mf1):.3f}")
    print(f"Weighted F1 {np.mean(wf1):.3f} ± {np.std(wf1):.3f}")
    print(f"Time: {int((time()-start)/60)} min")

    logger.info(f"Acc {np.mean(acc)*100:.2f}/{np.std(acc)*100:.2f}")
    logger.info(f"MacroF1 {np.mean(mf1)*100:.2f}/{np.std(mf1)*100:.2f}")

    with open(os.path.join(log_subdir, "perf.json"), "w") as f:
        json.dump(perf, f)


if __name__ == "__main__":
    main()
