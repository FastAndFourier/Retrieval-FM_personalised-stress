"""
    Extract sample, (label), and context with sliding window
    for unsupervised and supervised datasets

"""

import h5py
import numpy as np
import os
import scipy
from scipy.interpolate import interp1d
from scipy.signal import convolve
from scipy.stats import mode

import matplotlib.pyplot as plt

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from huggingface_hub import HfApi
from datasets import load_dataset
from datasets import Dataset as HFDataset


import torch
from torch.utils.data import Dataset

from typing import Iterable

from huggingface_hub import hf_hub_download

import random

from tqdm import tqdm

from model.utils import jittering, scaling, time_warp, window_slice

REF_SR = 4

CTXT_LEN = 512

#KEMOCON_CHANNEL = ["acc-x", "acc-y", "acc-z", "eda", "bvp", "temp"]
KEMOCON_CHANNEL = {
    "acc_x":"acc-x",
    "acc_y":"acc-y",
    "acc_z":"acc-z",
    "bvp":"bvp",
    "eda":"eda",
    "temp":"temp"
}


KEMOCON_LABEL = ["arousal", "valence"]
KEMOCON_SR = {"acc_x":32, "acc_y":32, "acc_z":32, "eda":4, "bvp":64, "temp":4, "arousal":4, "valence":4}


WESAD_CHANNEL = {
    "wrist_ACC_0":"acc_x",
    "wrist_ACC_1":"acc_y",
    "wrist_ACC_2":"acc_z",
    "wrist_BVP_0":"bvp",
    "wrist_EDA_0":"eda",
    "wrist_TEMP_0":"temp"
}


def load_wesad(path:str, win:float, hop:float, ctxt:float, padding:bool=True, noise=False):

    true_ctxt_len = []
    data = {}

    for k in KEMOCON_CHANNEL:
        data[k] = []
    for k in KEMOCON_CHANNEL:
        data["ctxt_"+k] = []
    
    data["stress"] = []
    data["user"] = []


    for session_id in tqdm(os.listdir(path), desc=f"Processing wesad for win = {win}, hop = {hop}"):


        # session_data = h5py.File(os.path.join(path, session_id, "channels.h5"), "r+")
        with h5py.File(os.path.join(path, session_id), "r") as session_data_h5:

            if noise:

                acc_energy = np.sum(np.stack((session_data_h5["wrist_ACC_0"], session_data_h5["wrist_ACC_1"], session_data_h5["wrist_ACC_2"]))**2, axis=0)
                session_data = {WESAD_CHANNEL[k]: add_noise(np.array(session_data_h5[k]), WESAD_CHANNEL[k], acc_energy) for k in WESAD_CHANNEL}
            else:
                session_data = {WESAD_CHANNEL[k]: np.array(session_data_h5[k]) for k in WESAD_CHANNEL}
            session_data["stress"] = np.array(session_data_h5["label"])


        L = int(1 + np.floor((len(session_data['eda']) - win*REF_SR)/(hop*REF_SR)))

        
        # for k in KEMOCON_CHANNEL:
        #     plt.figure()
        #     plt.plot(session_data[k])
        # plt.show()

        for l in range(L):


            start = int(l*hop*KEMOCON_SR["arousal"])
            end = start +int(win*KEMOCON_SR["arousal"])

            stress = mode(session_data["stress"][start:end])    

            if (stress.mode not in [1,2,3]) or (stress.count <= int(win*KEMOCON_SR["arousal"])/2):
                continue


            if l*hop*KEMOCON_SR["arousal"] < int(0.1*win*KEMOCON_SR["arousal"]):
                continue
            
            
            for k in KEMOCON_CHANNEL:

                channel = session_data[k][int(l*hop*KEMOCON_SR[k]):int(l*hop*KEMOCON_SR[k])+int(win*KEMOCON_SR[k])]
                
                channel_context = session_data[k][max(0, int(l*hop*KEMOCON_SR[k])-int(ctxt*KEMOCON_SR[k])):int(l*hop*KEMOCON_SR[k])]
                decimate_factor = int(KEMOCON_SR[k]/REF_SR)
                channel_context = channel_context[::decimate_factor]


                if padding:
                    channel_context = np.concatenate((channel_context, np.zeros(CTXT_LEN-len(channel_context))))
                else:
                    channel_context = interp1d(np.linspace(0, CTXT_LEN), channel_context)

                data[k].append(channel)
                data["ctxt_"+k].append(channel_context)
            
            data["user"].append(session_id.split('.')[0])
            data["stress"].append(int(stress.mode))

    df = pd.DataFrame(data)

    return df

class SupervisedDataset(Dataset):


    def __init__(self, df:pd.DataFrame, label_type:str, n_class:int, modalities:Iterable=KEMOCON_CHANNEL, 
                 downsample:bool=False, shuffle_context:bool=False, return_index:bool=False):
        
        super().__init__()
        

        if downsample:
            #print([np.stack(df[k])[:,::int(KEMOCON_SR[k]/REF_SR)] for k in KEMOCON_CHANNEL])
            self.data = {k: np.stack(df[k])[:,::int(KEMOCON_SR[k]/REF_SR)] for k in modalities}
        else:
            self.data = {k: np.stack(df[k]) for k in modalities}


        assert label_type in df.keys(), f"Label {label_type} is an invalid type of label (kemocon=arousal/valence, wesad=stress)"
        assert n_class in [2,3], f"{n_class} is not a valid number of classes (either 2 or 3)"

        self.label = df[label_type].to_numpy(dtype=int)

        self.user = df["user"].to_numpy(dtype=str)
        self.user_lbl_enc = LabelEncoder().fit(self.user)



        self.modalities = modalities
        

        if label_type == "stress":

            binned_label = self.label.copy()

            if n_class == 2:
                binned_label[binned_label==1] = 0
                binned_label[binned_label==3] = 0
                binned_label[binned_label==2] = 1
            else:
                binned_label = binned_label - 1
                
        else:

            binned_label = self.label.copy()

            if n_class == 3:

                binned_label[self.label<3] = 0
                binned_label[self.label==3] = 1
                binned_label[self.label>3] = 2

            if n_class==2:

                binned_label[self.label<=3] = 0
                binned_label[self.label>3] = 1
            
        self.label = binned_label

        self.context = np.array([np.stack(df["ctxt_"+k].to_numpy()) for k in modalities]).transpose(1,0,2)

        self.embedding = None
        self.return_index = return_index

        self.downsample = downsample

        if shuffle_context:
            self.shuffle_context()

    def select_subset(self, new_idx):

        self.label = self.label[new_idx]
        self.context = self.context[new_idx]
        self.user = self.user[new_idx]

        if self.embedding != None:
            self.embedding = self.embedding[new_idx]

        self.data = {k: v[new_idx] for k,v in self.data.items()}

    def add_subset(self, other_dataset, idx):

        self.label = np.concatenate((self.label, other_dataset.label[idx]))
        self.context = np.concatenate((self.context, other_dataset.context[idx]))
        self.user = np.concatenate((self.user, other_dataset.user[idx]))
        if self.embedding != None:
            self.embedding = np.concatenate((self.embedding, other_dataset.embedding[idx]))
        self.user_lbl_enc.fit(self.user)
        self.data = {k: np.concatenate((self.data[k], other_dataset.data[k][idx])) for k in self.data.keys()}


    def shuffle_context(self):

        new_X = []
        for u in np.unique(self.user):
            user_X = self.context[self.user == u]
            new_user_X = np.zeros_like(user_X)
            for c in range(user_X.shape[1]):
                new_user_X[:,c,:] = user_X[np.random.permutation(user_X.shape[0]), c, :]

            new_X.append(new_user_X)
        
        self.context = np.concatenate(new_X, axis=0)

    def __len__(self):
        return len(self.label)


    def __getitem__(self, index):

        data = {}
        for k in self.modalities:

            x = self.data[k][index]          
            
            data[k] = torch.from_numpy(x).float()


        context = torch.from_numpy(self.context[index]).float()
        label = torch.tensor(self.label[index], dtype=torch.long)

        u = self.user[index]
        if u.shape == ():
            u = np.array([u])
          
        user = torch.tensor(self.user_lbl_enc.transform(u).astype(int), dtype=torch.long)

    
        if self.return_index:
            return data, context, user, label, index
        else:
            return data, context, user, label,



class SelfSupervisedDataset(Dataset):


    def __init__(self, df:pd.DataFrame, modalities:Iterable=KEMOCON_CHANNEL, shuffle_context:bool=False):
        
        super().__init__()
    


        self.user = df["user"].to_numpy(dtype=str)

        self.modalities = modalities
        self.context = np.array([np.stack(df["ctxt_"+k].to_numpy()) for k in modalities]).transpose(1,0,2)
        self.dataset_name = df["dataset"].to_numpy()
        self.user = df["user"].to_numpy()
        self.user_list = np.unique(self.user)


        if shuffle_context:
            self.shuffle_context()


    def concat(self, other_dataset, percentage=0.05):

        idx = np.random.choice(len(other_dataset), size=int(percentage*len(other_dataset)), replace=False)

        self.context = np.concatenate([self.context, other_dataset.context[idx]], axis=0)
        self.dataset_name = np.concatenate([self.dataset_name, other_dataset.dataset_name[idx]])
        self.user = np.concatenate([self.user, other_dataset.user[idx]])
        
        return self 


    def shuffle_context(self):

        new_X = []
        for u in np.unique(self.user):
            user_X = self.context[self.user == u]
            new_user_X = np.zeros_like(user_X)
            for c in range(user_X.shape[1]):
                new_user_X[:,c,:] = user_X[np.random.permutation(user_X.shape[0]), c, :]

            new_X.append(new_user_X)
        
        self.context = np.concatenate(new_X, axis=0)

    def __len__(self):
        return len(self.dataset_name)


    def __getitem__(self, index):

        context = torch.from_numpy(self.context[index]).float()
        user = self.user[index]
        dataset_name = self.dataset_name[index]


        return context, user, dataset_name



def derivative(x:np.ndarray):
    return np.mean(x[1:]-x[:-1])

def energy(x:np.ndarray):
    return np.sqrt(np.sum(x**2))

def extract_feature(df, label_type, modalities):
    df_feature = pd.DataFrame()
    for c in modalities:
        arr = df[c]

        # These survive per-subject z-scoring: they measure shape, not level
        df_feature[c + "_slope"]  = arr.apply(derivative)          # mean 1st diff
        df_feature[c + "_ptp"]    = arr.apply(np.ptp)              # peak-to-peak
        df_feature[c + "_zcr"]    = arr.apply(                     # zero-crossing rate
            lambda x: np.sum(np.diff(np.sign(x)) != 0) / len(x))
        df_feature[c + "_kurt"]   = arr.apply(scipy.stats.kurtosis) # peakedness
        df_feature[c + "_skew"]   = arr.apply(scipy.stats.skew)     # asymmetry
        df_feature[c + "_mean"]   = arr.apply(np.mean)
        df_feature[c + "_min"]    = arr.apply(np.min)
        df_feature[c + "_max"]    = arr.apply(np.max)
        df_feature[c + "_energy"] = arr.apply(
            lambda x: np.sqrt(np.sum(x**2))
        )

        # These do NOT survive z-scoring — remove them
        # df_feature[c + "_mean"]   ← always ≈ 0
        # df_feature[c + "_std"]    ← always ≈ 1
        # df_feature[c + "_energy"] ← always ≈ window_length

    df_feature["user"]     = df["user"]
    df_feature[label_type] = df[label_type]
    return df_feature

def sanity_classif(df: pd.DataFrame, label_type: str, n_class: int):
    unique_user = df["user"].unique()

    # ---- Label binarization ----
    if label_type == "stress" and n_class == 2:
        df = df.copy()
        df.loc[df[label_type].isin([1, 3]), label_type] = 0
        df.loc[df[label_type] == 2, label_type] = 1

    if label_type in ["arousal", "valence"]:
        df = df.copy()
        binned = df[label_type].copy()
        if n_class == 3:
            binned[df[label_type] <  3] = 0
            binned[df[label_type] == 3] = 1
            binned[df[label_type] >  3] = 2
        elif n_class == 2:
            if label_type == "arousal":
                binned[df[label_type] <= 3] = 0
                binned[df[label_type] >  3] = 1
            else:
                binned[df[label_type] <  3] = 1
                binned[df[label_type] >= 3] = 0
        df[label_type] = binned

    print(f"N = {len(df)} | Label distribution: "
          f"{np.unique(df[label_type], return_counts=True)[1]/len(df)}")
    print(f"N users = {len(unique_user)}\n")

    acc, wf1, mf1 = [], [], []

    for u in unique_user:
        print("-" * 10, f"User {u}", "-" * 10)
        X_train = df[df["user"] != u].drop(columns=[label_type, "user"]).to_numpy()
        y_train = df[df["user"] != u][label_type].to_numpy()
        X_test  = df[df["user"] == u].drop(columns=[label_type, "user"]).to_numpy()
        y_test  = df[df["user"] == u][label_type].to_numpy()

        print(f"  Train: {np.unique(y_train, return_counts=True)}")
        print(f"  Test:  {np.unique(y_test,  return_counts=True)}")

        # if len(np.unique(y_test)) < 2:
        #     print("  [skip] test set has only one class\n")
        #     continue

        # scaler = StandardScaler().fit(X_train)
        # X_train = scaler.transform(X_train)
        # X_test  = scaler.transform(X_test)

        # class_weight="balanced" compensates for the heavy neutral-class skew
        clf  = RandomForestClassifier(
            max_depth=None,
            n_estimators=200,
        ).fit(X_train, y_train)
        pred = clf.predict(X_test)

        a  = accuracy_score(y_test, pred)
        wf = f1_score(y_test, pred, average="weighted")
        mf = f1_score(y_test, pred, average="macro")
        print(f"  Acc={a*100:.1f}%  Macro-F1={mf*100:.1f}%  Weighted-F1={wf*100:.1f}%")
        print(confusion_matrix(y_test, pred))
        print()
        acc.append(a); wf1.append(wf); mf1.append(mf)

    print(f"Accuracy       {np.mean(acc)*100:.2f} ± {np.std(acc)*100:.2f}")
    print(f"Macro F1       {np.mean(mf1)*100:.2f} ± {np.std(mf1)*100:.2f}")
    print(f"Weighted F1    {np.mean(wf1)*100:.2f} ± {np.std(wf1)*100:.2f}")

# def extract_feature(df, label_type, modalities):

#     df_feature = pd.DataFrame({})

#     for c in modalities:

#         df_feature[c+"_mean"] = df[c].apply(np.mean)
#         df_feature[c+"_std"] = df[c].apply(np.std)
#         df_feature[c+"_min"] = df[c].apply(np.min)
#         df_feature[c+"_max"] = df[c].apply(np.max)
#         df_feature[c+"_slope"] = df[c].apply(derivative)
#         df_feature[c+"_energy"] = df[c].apply(energy)
        
#     df_feature["user"] = df["user"]
#     df_feature[label_type] = df[label_type]

#     return df_feature
       

# def sanity_classif(df:pd.DataFrame, label_type:str, n_class:str):

#     unique_user = df["user"].unique()

#     if label_type == "stress" and n_class==2:
#         df.loc[(df[label_type]==1), label_type] = 0
#         df.loc[(df[label_type]==3), label_type] = 0
#         df.loc[(df[label_type]==2),label_type] = 1
    
#     # if label_type in ["arousal", "valence"] and n_class==2:
#     #     df.loc[df[label_type]==1, label_type] = 0
#     #     df.loc[df[label_type]==2, label_type] = 1

#     if label_type in ["arousal", "valence"]:

#         binned_label = df[label_type].copy()

#         if n_class == 3:

#             binned_label[df[label_type]<3] = 0
#             binned_label[df[label_type]==3] = 1
#             binned_label[df[label_type]>3] = 2

#         if n_class==2:

#             if label_type == "arousal":
#                 binned_label[df[label_type]<=3] = 0
#                 binned_label[df[label_type]>3] = 1
#             else:
#                 binned_label[df[label_type]<3] = 1
#                 binned_label[df[label_type]>=3] = 0
        
#         df[label_type] = binned_label


    
#     print("N = ", len(df), "Label Distribution", np.unique(df[label_type], return_counts=True))
#     print("N user = ", len(df["user"].unique()))
#     print()

#     acc, wf1, mf1 = [], [], []

#     for u in unique_user:

#         print("-"*10, f"User {u}", 10*"-")
        

#         X_train = df[df["user"]!=u].drop(columns=[label_type, "user"]).to_numpy()
#         y_train = df[df["user"]!=u][label_type].to_numpy()

#         X_test = df[df["user"]==u].drop(columns=[label_type, "user"]).to_numpy()
#         y_test = df[df["user"]==u][label_type].to_numpy()

#         print("Train distribution", np.unique(y_train, return_counts=True))
#         print("Test distribution", np.unique(y_test, return_counts=True))
#         print
        

#         scaler = StandardScaler().fit(X_train)
#         X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)


#         clf = RandomForestClassifier().fit(X_train, y_train)
#         pred = clf.predict(X_test)

#         print(accuracy_score(y_test, pred))
#         print(f1_score(y_test, pred, average="weighted"))
#         print(confusion_matrix(y_test, pred))
#         print()

#         acc.append(accuracy_score(y_test, pred))
#         wf1.append(f1_score(y_test, pred, average="weighted"))
#         mf1.append(f1_score(y_test, pred, average="macro"))
        
#     print(f"Accuracy {np.mean(acc)*100:.3f} / {np.std(acc)*100:.3f}")
#     print(f"Macro F1-score {np.mean(mf1)*100:.3f} / {np.std(mf1)*100:.3f}")
#     print(f"Weighted F1-score {np.mean(wf1)*100:.3f} / {np.std(wf1)*100:.3f}")

    



from torch.utils.data import DataLoader

def dataset_loading(name, win, hop, ctxt, cache_dir=None, noise=False):

    filename = f"{name}_{win}_{hop}_{ctxt}"
    if noise:
        filename += "_noise"

    file_path = hf_hub_download(
        repo_id="LouisSimon/UserEmbeddingSupervised",
        filename=f"{filename}.parquet",
        repo_type="dataset"
    )

    df = load_dataset('parquet', data_files=file_path, cache_dir=cache_dir)["train"].to_pandas()

    return df


def add_noise(signal, signal_type, acc_energy):

    # First add gaussian noise
    signal_noise = signal.copy()
    
    signal_noise += np.random.normal(0,0.02, len(signal))

    if signal_type == "bvp":
        # Add motion artifact
        acc_energy = (acc_energy - np.min(acc_energy))/np.ptp(acc_energy)
        filt = np.ones(32*5)
        acc_energy = convolve(acc_energy, filt, mode='same')/len(filt)

        f_up = interp1d(np.arange(0, len(acc_energy)/32, 1/32), acc_energy, fill_value="extrapolate")
        acc_energy = f_up(np.arange(0, len(acc_energy)/32, 1/64))

        motion = (1 + acc_energy)

        signal_noise *= motion

    elif signal_type == "eda":
        # Add spikes for contact / motion artefacts
        spikes = np.random.choice(np.arange(len(signal)), int(0.05*len(signal)))
        signal_noise[spikes] += np.random.normal(0, 0.15, len(spikes))

    elif signal_type == "temp":
        # Add drift
        drift = np.random.random()*0.5*np.linspace(0,1,len(signal)) 
        signal_noise += drift


    else:
        signal_noise = signal


    return signal_noise






if __name__ == "__main__":

    df = dataset_loading("wesad", 60, 3, 120, noise=False)


    print("Dataset loaded")
    n_class, label_type = 3, "stress"
    df_feature = extract_feature(df, label_type, ["eda", "bvp", "temp", "acc_x", "acc_y", "acc_z"])
    sanity_classif(df_feature, label_type, n_class=n_class)


    



    
