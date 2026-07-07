"""
Linear probing of FM embeddings with a linear SVM (LOSO).
Applies isotropic post-processing before fitting.

Usage:
    python scripts/linear_probe.py \
        --emb_file embeddings/wesad_stress_moment.npz \
        --max_d 7 --channel_pool concat
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.utils import PostProcessor


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--emb_file",     required=True)
    p.add_argument("--max_d",        type=int, default=7)
    p.add_argument("--auto_max_d",   action="store_true")
    p.add_argument("--channel_pool", choices=["concat", "mean"], default="concat")
    p.add_argument("--C",            type=float, default=1.0)
    p.add_argument("--log_dir",      default="logs/linear_probe")
    p.add_argument("--run_name",     default="")
    return p.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.log_dir, exist_ok=True)

    saved = np.load(args.emb_file, allow_pickle=True)
    emb   = saved["embeddings"]          # (N, C, D)
    labels = saved["labels"]             # (N,)
    users  = saved["users"]              # (N,)


    if args.channel_pool == "concat":
        emb = emb.reshape(len(emb), -1)  # (N, C*D)
    else:
        emb = emb.mean(axis=1)           # (N, D)

    


    # Accuracy    81.19 ± 9.25
    # Macro F1    73.97 ± 10.66
    # Weighted F1 79.91 ± 9.35

    print(f"Embeddings: {emb.shape}  labels: {labels.shape}  users: {np.unique(users)}")

    loso_users = np.unique(users)
    acc, mf1, wf1 = [], [], []
    perf = {}

    for u in loso_users:
        train_mask = users != u
        test_mask  = users == u

        X_train, y_train = emb[train_mask], labels[train_mask]
        X_test,  y_test  = emb[test_mask],  labels[test_mask]

        # isotropic post-processing on train, applied to test
        # max_d = None if args.auto_max_d else args.max_d
        # iso = PostProcessor(X_train, max_D=max_d)
        # iso.fit()
        # X_train_iso = iso.transform(X_train)
        # X_test_iso  = iso.transform(X_test)

        # pca = PCA().fit(X_train)
        # threshold = 0.95  # For 90% explained variance
        # cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
        # n_components = np.argmax(cumulative_variance >= threshold) + 1
        # print(f"Optimal number of components = {n_components}")

        # pca_optimal = PCA(n_components).fit(X_train)
        # X_train_iso, X_test_iso = pca_optimal.transform(X_train), pca_optimal.transform(X_test)
        
        X_train_iso, X_test_iso = X_train, X_test

        # standard scaling after iso
        scaler = StandardScaler()
        X_train_iso = scaler.fit_transform(X_train_iso)
        X_test_iso  = scaler.transform(X_test_iso)

        clf = SVC(C=args.C, max_iter=10000)
        clf.fit(X_train_iso, y_train)
        pred = clf.predict(X_test_iso)

        a = accuracy_score(y_test, pred)
        m = f1_score(y_test, pred, average="macro")
        w = f1_score(y_test, pred, average="weighted")
        acc.append(a); mf1.append(m); wf1.append(w)
        perf[str(u)] = [a, m, w]

        print(f"User {u:>4}  acc={a*100:.1f}  mf1={m*100:.1f}  wf1={w*100:.1f}")
        print(confusion_matrix(y_test, pred))

    print(f"\nAccuracy    {np.mean(acc)*100:.2f} ± {np.std(acc)*100:.2f}")
    print(f"Macro F1    {np.mean(mf1)*100:.2f} ± {np.std(mf1)*100:.2f}")
    print(f"Weighted F1 {np.mean(wf1)*100:.2f} ± {np.std(wf1)*100:.2f}")

    model_name = os.path.splitext(os.path.basename(args.emb_file))[0]
    prefix = f"{args.run_name}_" if args.run_name else ""
    out_stem = os.path.join(args.log_dir, f"{prefix}{model_name}_maxd{args.max_d}")

    with open(f"{out_stem}_perf.json", "w") as f:
        json.dump({"perf": perf, "args": vars(args),
                   "mean_acc": float(np.mean(acc)),
                   "mean_mf1": float(np.mean(mf1)),
                   "mean_wf1": float(np.mean(wf1))}, f, indent=2)
    print(f"Saved → {out_stem}_perf.json")


if __name__ == "__main__":
    main()
