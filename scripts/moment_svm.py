import random
import numpy as np
import os
import torch
import json

import argparse

from momentfm import MOMENTPipeline

from model.utils import extract_moment_embedding
from load_dataset import dataset_loading, SupervisedDataset

from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, train_test_split

from model.utils import PostProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"

parser = argparse.ArgumentParser()
parser.add_argument('--subject', nargs='+', default=None)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--noise', action="store_true")

def fit_svm(features: np.ndarray, y: np.ndarray, MAX_SAMPLES: int = 10000):
    nb_classes = np.unique(y, return_counts=True)[1].shape[0]
    train_size = features.shape[0]

    svm = SVC(C=100000, gamma="scale")
    if train_size // nb_classes < 5 or train_size < 50:
        return svm.fit(features, y)
    else:
        print("Finding the best C with Cross Validation")
        grid_search = GridSearchCV(
            svm,
            {
                "C": [0.001, 0.01, 0.1, 1, 10, 100],
                "kernel": ["rbf"],
                "degree": [3],
                "gamma": ["scale"],
                "coef0": [0],
                "shrinking": [True],
                "probability": [False],
                "tol": [0.001],
                "cache_size": [200],
                "class_weight": [None],
                "verbose": [False],
                "max_iter": [10000000],
                "decision_function_shape": ["ovr"],
            },
            cv=5,
            n_jobs=10,
            verbose=2
        )
        # If the training set is too large, subsample MAX_SAMPLES examples
        if train_size > MAX_SAMPLES:
            split = train_test_split(
                features, y, train_size=MAX_SAMPLES, random_state=0, stratify=y
            )
            features = split[0]
            y = split[2]

        grid_search.fit(features, y)
        return grid_search.best_estimator_

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__ == "__main__":

    args = parser.parse_args()

    SEED = args.seed

    set_seed(SEED)

    dataset = "wesad"
    n_class, label_type = 3, "stress"
    modalities = ["acc_x", "acc_y", "acc_z", "eda", "bvp", "temp"]
    # 
    
    win, hop = 60, 3
    downsample = True
    
    if dataset == "wesad":
        df = dataset_loading("wesad", win, hop, 120)
    
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    
    moment = MOMENTPipeline.from_pretrained(
        "AutonLab/MOMENT-1-base", 
        model_kwargs={'task_name': 'embedding'}
    ).to(device)
    
    moment.init()

    print("Number of parameters", np.sum(p.numel() for p in moment.parameters()))


    moment.eval()

    perf = {}
    acc, mf1, wf1 = [], [], []

    for idx_u, user in enumerate(np.unique(df["user"])):

        print("-"*10, f"User {user} ({idx_u+1}|{len(np.unique(df['user']))})", 10*"-")

        dataset_train = SupervisedDataset(
            df[df["user"] != user], label_type, n_class, 
            modalities=modalities, downsample=downsample
        )
        
        dataset_test = SupervisedDataset(
            df[df["user"] == user], label_type, n_class, 
            modalities=modalities, downsample=downsample
        )



        extract_moment_embedding(dataset_train, moment, device, from_context=False, normalize=None)
        extract_moment_embedding(dataset_test, moment, device, from_context=False, normalize=None)

        iso_processor = PostProcessor(dataset_train.embedding, max_D=7)
        iso_processor.fit()

        dataset_train.embedding = iso_processor.transform(dataset_train.embedding)
        dataset_test.embedding = iso_processor.transform(dataset_test.embedding)

        print("Fitting svm for user", user)
        clf = SVC(C=50, kernel="rbf", verbose=False).fit(dataset_train.embedding, dataset_train.label)
        #fit_svm(features=dataset_train.embedding, y=dataset_train.label)
        y_pred = clf.predict(dataset_test.embedding)

        acc.append(accuracy_score(dataset_test.label, y_pred))
        mf1.append(f1_score(dataset_test.label, y_pred, average="macro"))
        wf1.append(f1_score(dataset_test.label, y_pred, average="weighted"))

        perf[user] = [acc[-1], mf1[-1], wf1[-1]]

        print(f"Accuracy = {acc[-1]*100:.3f}")
        print(f"Macro F1-score = {mf1[-1]*100:.3f}")
        print(f"Weighted F1-score = {wf1[-1]*100:.3f}")

    print(f"Accuracy {np.mean(acc):.3f} / {np.std(acc):.3f}")
    print(f"Macro F1-score {np.mean(mf1):.3f} / {np.std(mf1):.3f}")
    print(f"Weighted F1-score {np.mean(wf1):.3f} / {np.std(wf1):.3f}")

    #     perf["acc"].append(accuracy_score(dataset_test.label, y_pred))
    #     perf["mf1"].append(f1_score(dataset_test.label, y_pred, average="macro"))
    #     perf["wf1"].append(f1_score(dataset_test.label, y_pred, average="weighted"))

    #     print("="*60, f"Performance for user {user}", "="*60)
    #     print(f"Accuracy = {perf['acc'][-1]*100:.2f}")
    #     print(f"Macro F1-score = {perf['mf1'][-1]*100:.2f}")
    #     print(f"Weighted F1-score = {perf['wf1'][-1]*100:.2f}")
    #     print("="*120)


    # print("TSFM + SVM")
    # print(f"Accuracy = {np.mean(perf['acc'])*100:.2f} / {np.std(perf['acc'])*100:.2f}")
    # print(f"Macro F1-score = {np.mean(perf['mf1'])*100:.2f} / {np.std(perf['mf1'])*100:.2f}")
    # print(f"Weighted F1-score = {np.mean(perf['wf1'])*100:.2f} / {np.std(perf['wf1'])*100:.2f}")

    with open(f'perf.json', 'w') as fp:
        json.dump(perf, fp)
