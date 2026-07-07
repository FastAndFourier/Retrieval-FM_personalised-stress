import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR, ExponentialLR, CosineAnnealingLR
import random

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from torch.nn.utils import weight_norm
from sklearn.metrics import accuracy_score, f1_score

from .utils import TemporalConvNet, augment_collate_fn, get_cosine_scheduler_with_warmup, FocalLoss
from .tcn_transformer import TCN_TRANS

from tqdm import tqdm

from time import time
import os

import logging

from copy import deepcopy

from typing import List, Dict, Union

MODALITIES = ["acc", "eda", "bvp", "temp"]

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class EmotionHead(nn.Module):

    def __init__(self, input_dim, output_dim=2, dropout=0.1):
        super(EmotionHead, self).__init__()        


        self.fc_layers = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(), nn.Dropout(dropout)
        )


        self.output_layer = nn.Linear(input_dim, output_dim)

        self.n_class = output_dim

    def forward(self, x):
        features = self.fc_layers(x)
        return self.output_layer(features)

class SupervisedNet(nn.Module):

    def __init__(
            self, 
            encoder:nn.Module, 
            output_dim:int=2,
            dropout:float=0.2,
    ):
    
        super(SupervisedNet, self).__init__()


        self.encoder = encoder
        self.classif_head = EmotionHead(encoder.hidden_dim, output_dim, dropout)


    def forward(self, **kwargs):


        x = self.encoder(**kwargs)        
        out = self.classif_head(x)

        return {"pred":out, "user":None, "user_emb":None}
    
class PersonalizedSupervisedNet(nn.Module):

    def __init__(
            self, 
            encoder:nn.Module, 
            output_dim:int=2,
            dropout:float=0.2,
    ):
    
        super(PersonalizedSupervisedNet, self).__init__()


        self.encoder = encoder
        self.classif_head = EmotionHead(encoder.hidden_dim, output_dim, dropout)


    def forward(self, context, **kwargs):


        x, z_u, z_sample, u = self.encoder(context, **kwargs)      
        out = self.classif_head(x)


        return {"pred":out, "user":u, "user_emb":z_u}
    
class EnsembleSupervisedNet(nn.Module):

    def __init__(
            self,
            encoder:nn.Module,
            output_dim:int=2,
            dropout:float=0.2,
            weighting_mode:str="fixed",   # "fixed" | "learned" | "sigmoid_concat"
            lambda_weight:float=0.5,      # initial / fixed lambda (base weight)
    ):

        super(EnsembleSupervisedNet, self).__init__()

        self.encoder = encoder
        self.classif_head_perso = EmotionHead(encoder.hidden_dim, output_dim, dropout)
        self.classif_head_base = EmotionHead(encoder.sample_encoder.hidden_dim, output_dim, dropout)

        self.weighting_mode = weighting_mode

        if weighting_mode == "perso_only":
            pass
        elif weighting_mode == "fixed":
            self.lambda_weight = lambda_weight
        elif weighting_mode == "learned":
            init_logit = float(torch.logit(torch.tensor(lambda_weight)))
            self.lambda_logit = nn.Parameter(torch.tensor(init_logit))
        elif weighting_mode == "sigmoid_concat":
            base_dim = encoder.sample_encoder.hidden_dim
            perso_dim = encoder.hidden_dim
            self.gate = nn.Linear(base_dim + perso_dim, 1)
        else:
            raise ValueError(f"Unknown weighting_mode: {weighting_mode}")


    def _compute_lambda(self, z_base, x_perso):
        if self.weighting_mode == "fixed":
            return self.lambda_weight
        elif self.weighting_mode == "learned":
            return torch.sigmoid(self.lambda_logit)
        else:  # sigmoid_concat
            return torch.sigmoid(self.gate(torch.cat([z_base, x_perso], dim=-1)))  # (B, 1)


    def forward(self, context, **data):

        x_perso, z_u, z_sample, u = self.encoder(context, **data)
        out_perso = self.classif_head_perso(x_perso)

        z_base = torch.max(z_sample, dim=1)[0]
        out_base = self.classif_head_base(z_base)

        if self.weighting_mode == "perso_only":
            out_mixed = out_perso
        else:
            lam = self._compute_lambda(z_base, x_perso)
            out_mixed = lam * out_base + (1 - lam) * out_perso

        return {"pred": out_mixed, "pred_perso": out_perso, "pred_base": out_base,
                "z_base": z_base, "z_perso": x_perso, "user": u, "user_emb": z_u}
    
# class CNNEncoder(nn.Module):

#     def __init__(self, input_dim=6, p=0):
#         super(CNNEncoder, self).__init__()



#         self.encoder = nn.Sequential(
#             nn.Conv1d(input_dim, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(p),
#             nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(p),
#             nn.Conv1d(128, 256, kernel_size=3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1)
#         )

#         self.hidden_dim = 256



#     def forward(self, **modalities):

#         x = torch.stack([modalities[m] for m in modalities]).transpose(0,1)
#         x = self.encoder(x).squeeze(-1) 

#         return x
    



class CNNLSTM(nn.Module):

    def __init__(self, modalities=MODALITIES, hidden_dim=256, use_batchnorm=False, p=0, bidirectional=False, n_layers=2, return_seq=False):
        super(CNNLSTM, self).__init__()


        module_dict = {}

        

        for m in modalities:
            if "acc" in m and "acc" not in list(module_dict.keys()):
                module_dict["acc"] = TemporalConvNet(num_inputs=3, num_channels=[16, 16], use_batchnorm= use_batchnorm, kernel_size=5, dropout=p)
            elif "acc" not in m:
                module_dict[m] = TemporalConvNet(num_inputs=1, num_channels=[16, 16], use_batchnorm= use_batchnorm, kernel_size=5, dropout=p)


        self.temporal_enc = nn.ModuleDict(module_dict)

        self.modalities = modalities


        self.sig = nn.Sigmoid()
        self.fused_dim = 16*len(module_dict)
        self.hidden_dim = hidden_dim*(1+bidirectional)
        self.n_layers = n_layers
        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size=self.fused_dim, hidden_size=self.hidden_dim, 
            batch_first=True, num_layers=self.n_layers, 
            bidirectional=self.bidirectional
        )

        self.return_seq = return_seq

        self.use_batchnorm = use_batchnorm
        if self.use_batchnorm:
            self.norm = nn.BatchNorm1d(self.hidden_dim)

        self.drop = nn.Dropout(p=p)



    def forward(self, **modalities):

        bz, len = list(modalities.values())[0].size() 

        z = []
        has_acc = False
        for m in self.modalities:
            if "acc" in m and not(has_acc):
                acc = torch.stack([modalities['acc_x'], modalities['acc_y'], modalities['acc_z']]).transpose(0, 1)
                z.append(self.temporal_enc["acc"](acc))
                has_acc = True
            elif "acc" not in m:
                x = modalities[m].unsqueeze(1)
                z.append(self.temporal_enc[m](x))

        # From (M, bz, d, L) to (bz, L, d)
        z = self.sig(torch.stack(z).transpose(0,1))
        z = z.reshape(bz, self.fused_dim , len).transpose(1,2)
       
        out, (hn, _) = self.lstm(z)


        # if self.use_batchnorm:
        #     z = self.norm(hn[-1])
        # else:
        #     z = hn[-1]
     

        if self.return_seq:
            z = out
        else:
            z = hn[-1]

        if self.use_batchnorm:
            z = self.norm(z)

        z = self.drop(z)

        return z




class TcnTransformerWrapper(nn.Module):

    def __init__(self, 
                 tcn_nfilters = [16, 16],
                 tcn_kernel_size = 6,
                 tcn_dropout = 0.2, 
                 trans_d_model = 64, 
                 trans_n_heads = 2, trans_num_layers = 2, 
                 trans_dim_feedforward = 128, 
                 shared_embed_dim = 64,
                 trans_dropout=0.2, 
                 trans_activation='relu', trans_norm='LayerNorm', 
                 trans_freeze=False):
        super(TcnTransformerWrapper, self).__init__()


        self.transformer = TCN_TRANS(
                  tcn_nfilters,
                  tcn_kernel_size,
                  tcn_dropout, 
                  trans_d_model, 
                  trans_n_heads, trans_num_layers, 
                  trans_dim_feedforward, 
                  shared_embed_dim,
                  trans_dropout, 
                  trans_activation, trans_norm, 
                  trans_freeze)

        self.hidden_dim = trans_d_model*3


    def forward(self, **modalities):

        x = list(modalities.values())
        x1, x2, x3 = self.transformer(x[0], x[1], x[2])

        x1 = x1.permute(1,2,0)  
        x2 = x2.permute(1,2,0)  
        x3 = x3.permute(1,2,0)  
        
        x1 = F.avg_pool1d(x1, kernel_size = x1.shape[-1], stride=1).squeeze(-1)
        x2 = F.avg_pool1d(x2, kernel_size = x2.shape[-1], stride=1).squeeze(-1)
        x3 = F.avg_pool1d(x3, kernel_size = x3.shape[-1], stride=1).squeeze(-1)
        
        x = torch.cat((x1, x2, x3), dim= 1)

        return x
        


import torch
import torch.nn as nn
import math


# class ResidualConvBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size, padding):
#         super(ResidualConvBlock, self).__init__()
#         self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
#         self.pool = nn.MaxPool1d(2)
#         self.shortcut_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, padding=0)
#         self.shortcut_pool = nn.MaxPool1d(2)

#     def forward(self, x):
#         residual = x
#         out = self.conv(x)
#         out = self.pool(out)
#         residual = self.shortcut_pool(self.shortcut_conv(residual))
#         return out + residual


class MultiScaleResidualConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels//3, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels, out_channels//3, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(in_channels, out_channels//3, kernel_size=7, padding=3)
        self.residual = nn.Conv1d(in_channels, out_channels, kernel_size=1)

        self.dropout = nn.Dropout(p=dropout)
        self.norm = nn.BatchNorm1d(out_channels)
        
    def forward(self, x):

        out1 = self.conv1(x)
        out2 = self.conv2(x)
        out3 = self.conv3(x)
        
        out = torch.cat([out1, out2, out3], dim=1)

        residual = self.residual(x)
        
        out = out + residual
        out = self.norm(out)
        out = F.relu(out)
        out = self.dropout(out)

        return out
    
class InceptionConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout):
        super().__init__()


    
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels//5, kernel_size=1),
            nn.BatchNorm1d(out_channels//5),
            nn.ReLU()
        )

        self.conv3 = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm1d(in_channels),
            nn.ReLU(),
            nn.Conv1d(in_channels, out_channels//5, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels//5),
            nn.ReLU()
        )

        self.conv5 = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm1d(in_channels),
            nn.ReLU(),
            nn.Conv1d(in_channels, out_channels//5, kernel_size=5, padding=2),
            nn.BatchNorm1d(out_channels//5),
            nn.ReLU()
        )

        self.conv7 = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm1d(in_channels),
            nn.ReLU(),
            nn.Conv1d(in_channels, out_channels//5, kernel_size=7, padding=3),
            nn.BatchNorm1d(out_channels//5),
            nn.ReLU()
        )

        self.maxpool = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, out_channels//5, kernel_size=1),
            nn.BatchNorm1d(out_channels//5),
            nn.ReLU()
        )

        self.drop = nn.Dropout(p=dropout)

        self.maxpool_global = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
  
    def forward(self, x):

        out = torch.cat([
            self.conv1(x), self.conv3(x), 
            self.conv5(x), self.conv7(x),
            self.maxpool(x)
        ], dim=1)

        out = self.drop(out)
        out = self.maxpool_global(out)

        return out


class CrossAttentionFusion(nn.Module):
    def __init__(self, num_modalities, input_dim, d_model=128, nhead=4, dropout=0.1):
        super(CrossAttentionFusion, self).__init__()
        self.num_modalities = num_modalities
        self.d_model = d_model
        self.nhead = nhead
        self.dropout = dropout

        # Cross-attention layers for each pair of modalities
        self.cross_attentions = nn.ModuleDict({
            f"{m1}->{m2}": nn.MultiheadAttention(input_dim, nhead, dropout=dropout)
            for m1 in range(num_modalities) for m2 in range(num_modalities) if m1 != m2
        })

        # M*(M-1)*D
        self.proj = nn.Linear(num_modalities*(num_modalities-1)*input_dim, d_model)

       
    def forward(self, modalities):
        """
        modalities: List of tensors with shape (M, N, L, D)
        """
        M, N, L, D = modalities.shape

        # Prepare a list to store cross-attention outputs
        cross_attention_outputs = []

        # Compute cross-attention for each pair of modalities
        for m1 in range(self.num_modalities):
            for m2 in range(self.num_modalities):
                if m1 != m2:
                    key = f"{m1}->{m2}"
                    query = modalities[m1].transpose(0,1)  # (N, L, D) -> (N, D, L) -> (L, N, D)
                    key_value = modalities[m2].transpose(0,1)
                    # Cross-attention
                    attn_output, _ = self.cross_attentions[key](
                        query, key_value, key_value
                    )
                    cross_attention_outputs.append(attn_output.transpose(0, 1))  # (L, N, D) -> (N, L, D)

        # Concatenate all cross-attention outputs along the feature dimension
        concatenated_output = torch.cat(cross_attention_outputs, dim=-1)  # (N, L, M*(M-1)*D)
        proj_output = self.proj(concatenated_output)

        return proj_output


    
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=240):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]
    
class tAPE(nn.Module):
    def __init__(self, d_model, seq_length=240):
        super().__init__()

        self.d_model = d_model
        n_freq = (d_model + 1) // 2

        freqs = 100 ** (-2 * torch.arange(n_freq) / d_model)
        freqs = freqs * d_model / seq_length

        self.register_buffer("freqs", freqs)

    def forward(self, x):
        # x: [seq_len, batch, d_model]  (Transformer format)
        seq_len = x.size(0)

        pos = torch.arange(seq_len, device=x.device).unsqueeze(1)   # [seq_len, 1]
        angles = pos * self.freqs.unsqueeze(0)                       # [seq_len, n_freq]

        sin = torch.sin(angles)
        cos = torch.cos(angles)

        pe = torch.stack((sin, cos), dim=-1)                         # [seq_len, n_freq, 2]
        pe = pe.flatten(-2)                                          # [seq_len, 2*n_freq]
        pe = pe[:, :self.d_model]                                    # [seq_len, d_model]

        pe = pe.unsqueeze(1)                                         # [seq_len, 1, d_model]
        return pe


class CNNEncoder(nn.Module):

    def __init__(
            self, modalities, n_block=1, n_filt=16,
            p_encoder=0.1, dim_fuse="feature",
            hidden_dim=128, max_len=2048
    ):

        super(CNNEncoder, self).__init__()

        module_dict = {}    
        self.modalities = modalities 


        for m in modalities:

            if m in ["acc", "physio"]:
                module_dict[m] = [MultiScaleResidualConv(3, n_filt, p_encoder)]
                for _ in range(n_block-1):
                    module_dict[m].append(MultiScaleResidualConv(n_filt, n_filt, p_encoder)) 
            else:
                module_dict[m] = [MultiScaleResidualConv(1, n_filt, p_encoder)]
                for _ in range(n_block-1):
                    module_dict[m].append(MultiScaleResidualConv(n_filt, n_filt, p_encoder)) 

            module_dict[m] = nn.ModuleList(module_dict[m])

        self.dim_fuse = dim_fuse

        if self.dim_fuse == "feature":
            self.fuse = nn.Linear(n_filt*len(self.modalities), hidden_dim)
        elif self.dim_fuse == "temporal":
            self.fuse = nn.Linear(n_filt, hidden_dim)


        self.temporal_enc = nn.ModuleDict(module_dict)
        #self.pos_encoder = PositionalEncoding(hidden_dim, max_len)
       

    def forward(self, **modalities):
       

        z = []


        for m in self.modalities:

            if m == "acc":
                acc = torch.stack([modalities['acc_x'], modalities['acc_y'], modalities['acc_z']], dim=1)
                for block in self.temporal_enc["acc"]:
                    acc = block(acc)
                z.append(acc.transpose(1,2))

            elif m == "physio":

                physio = torch.stack([modalities['eda'], modalities['bvp'], modalities['temp']], dim=1)
                for block in self.temporal_enc["physio"]:
                    physio = block(physio)
                z.append(physio.transpose(1,2))
            
            else:
                x = modalities[m].unsqueeze(1)
                for block in self.temporal_enc[m]:
                    x = block(x)
                    
                z.append(x.transpose(1,2))

        # Concatenate along the feature dimension: (B, L, d_model)
        if self.dim_fuse == "feature":
            z = self.fuse(torch.cat(z, dim=-1))

        # Concatenate along the temporal dimension: (B, C*L, d_model)
        elif self.dim_fuse == "temporal":
            z = self.fuse(torch.cat(z, dim=1))

        #z = self.pos_encoder(z)

        return z


class PatchEmbedding(nn.Module):

    def __init__(
            self, modalities: List, patch_dim:Dict, stride:Dict,
            dim_fuser:str="feature", hidden_dim:int=32, 
            d_model=256, p_encoder:float=0.1, max_len=2048
    ):
        super(PatchEmbedding, self).__init__()

        """
        
            dim_fuser = [feature, temporal]:
                - `feature`: From (B, C, N, P) to (B, N, D) 
                - `temporal`: From (B, C, N, P) to (B, C*N, D)
        
        """

        self.modalities = modalities
        self.patch_dim = patch_dim
        self.stride = stride
        self.dim_fuser = dim_fuser

        if dim_fuser=="feature":
            module_dict = {}
            for m in modalities:
                module_dict[m] = nn.Linear(patch_dim[m], hidden_dim)
            module_dict["proj"] = nn.Linear(len(modalities)*hidden_dim, d_model)
            
        else:

            module_dict = {}
            for m in modalities:
                module_dict[m] = nn.Linear(patch_dim[m], d_model)
            self.modality_embedding = nn.Parameter(torch.randn(len(modalities), d_model))
            nn.init.xavier_uniform_(self.modality_embedding)


        
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.patch_layer = nn.ModuleDict(module_dict)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p_encoder)


    def forward(self, **modalities):

        patches = {}
        for m in self.modalities:
            patches[m] = modalities[m].unfold(dimension=-1, size=self.patch_dim[m], step=self.stride[m])


        if self.dim_fuser=="feature":

            n_patches_list = [patches[m].shape[1] for m in self.modalities]
            
            if len(set(n_patches_list)) > 1:
                
                max_n_patch = min(set(n_patches_list))
                for m in self.modalities:
                    patches[m] = patches[m][:,:max_n_patch]
                  
                #raise ValueError(f"Feature fusion requires same n_patches. Got: {dict(zip(self.modalities, n_patches_list))}")
            
            z = torch.cat([self.patch_layer[m](patches[m]) for m in self.modalities], dim=-1)
            z = self.patch_layer["proj"](z)
            z = self.pos_encoder(z)

        else:
            z_list = []
            for i, m in enumerate(self.modalities):
                z_m = self.patch_layer[m](patches[m])
                z_m = z_m + self.modality_embedding[i].unsqueeze(0).unsqueeze(0)
                z_m = self.pos_encoder(z_m)
                z_list.append(z_m)
            
            z = torch.cat(z_list, dim=1)
        
        z = self.norm(z)
        z = self.dropout(z)

        return z




import matplotlib.pyplot as plt


class TransformerEncoder(nn.Module):
    def __init__(
        self, modalities, encoder,
        d_model=128, ffn_dim=2048, nhead=4, num_layers=2, 
        p_transf=0.1, return_seq=False,
    ):
        super(TransformerEncoder, self).__init__()

        self.modalities = modalities
        self.hidden_dim = d_model
        self.return_seq = return_seq

        
        self.encoder = encoder
        
        self.pe = PositionalEncoding(d_model)
        self.dropout_pe = nn.Dropout(p=0.2)

        # Transformer encoder
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, ffn_dim, p_transf)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers, enable_nested_tensor=False)

        # # Layer normalization
        self.norm = nn.LayerNorm(d_model)

        # Dropout
        self.drop = nn.Dropout(p_transf)

    def forward(self, **modalities):
       

        z = self.encoder(**modalities)


        # Transformer expects (L, N, d_model)
        z = z.transpose(0, 1)

        z = self.dropout_pe(z + self.pe(z))

        # Pass through transformer encoder
        z = self.transformer_encoder(z)

        # Apply layer normalization
        z = self.norm(z)

        if self.return_seq:
            # Transpose back to (L, N, d_model)
            z = z.transpose(0, 1)
        else:
            # Take the mean over the sequence dimension: (N, d_model)
            z = z.max(dim=0)[0]

        # Apply dropout
        z = self.drop(z)

        return z



class LSTMEncoder(nn.Module):
    def __init__(
        self, modalities, encoder,
        hidden_dim=128, num_layers=1, dropout=0.1,
        rnn_type="lstm", bidirectional=True, return_seq=False,
    ):
        super(LSTMEncoder, self).__init__()

        self.modalities = modalities
        self.return_seq = return_seq
        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim * 2 if bidirectional else hidden_dim

        self.encoder = encoder

        rnn_cls = nn.LSTM if rnn_type.lower() == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=encoder.fuse.out_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.norm = nn.LayerNorm(self.hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, **modalities):
        z = self.encoder(**modalities)  # (N, L, d_enc)

        out, _ = self.rnn(z)  # (N, L, hidden_dim)

        out = self.norm(out)

        if self.return_seq:
            z = out
        else:
            z = out.max(dim=1)[0]  # (N, hidden_dim)

        return self.drop(z)


class BaselineTrainer:

    def __init__(self, model, device, save=False, path_save=".", model_name="model.pth"):
        
        self.device = device
        self.model = model.to(device)
        self.best_model = self.model.state_dict()
        self.path = path_save
        self.model_name = model_name
        self.save = save

        self.logger = logging.getLogger("expe-logger")


    def fit(
            self, train_dataset, val_dataset=None,
            n_epochs=100, batch_size=32, lr=0.001, weight_decay=1e-5,
            p_aug=0., ea_epoch=None, use_scheduler=False, scheduler_params={},
            verbose=0, use_class_weight=False, use_focal_loss=False, focal_gamma=2.0
    ):

        loader = DataLoader(train_dataset, batch_size=batch_size, 
                            shuffle=True, num_workers=0, #generator=torch.Generator().manual_seed(42),
                            collate_fn=lambda batch: augment_collate_fn(batch, p_aug))
        

        optimizer = torch.optim.AdamW(params=self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        if use_scheduler:

            if scheduler_params["warmup"]:
                scheduler = get_cosine_scheduler_with_warmup(optimizer, scheduler_params["T_warmup"], scheduler_params["T_max"], scheduler_params["eta_min"])
            else:
                scheduler = CosineAnnealingLR(optimizer, scheduler_params["T_max"], scheduler_params["eta_min"])

        print("LR = ", optimizer.param_groups[0]['lr'])

        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(train_dataset.label),
            y=train_dataset.label
        )

        weight=torch.FloatTensor(class_weights).to(self.device)

        w = weight if use_class_weight else None
        if use_focal_loss:
            criterion = FocalLoss(gamma=focal_gamma, weight=w)
        else:
            criterion = nn.CrossEntropyLoss(weight=w)
        
        

        best_val_f1 = 0

        train_loss_list = []
        val_loss_list = []
        
        if ea_epoch == None:
            ea_epoch = n_epochs
        
        ea_counter = ea_epoch


        for e in range(n_epochs):

            self.model.train()

            epoch_loss = 0
            epoch_grad = 0
            start_epoch = time()


            self.model.train()
            for (data, _, _, label) in loader:

                optimizer.zero_grad()

                label = label.to(self.device)
                for ch in data:
                    data[ch] = data[ch].to(self.device)

                out = self.model(**data)

                loss = criterion(out["pred"], label)
                
                loss.backward()

                #total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
                
                total_norm = np.sqrt(np.mean([torch.norm(p.grad, p=2).cpu().numpy() for p in self.model.parameters() if p.requires_grad]))
                epoch_grad += total_norm / len(loader)
                

                
                optimizer.step()
                epoch_loss += loss.item()/len(loader)

            train_loss_list.append(epoch_loss)
            current_lr = optimizer.param_groups[0]["lr"]
            msg_perf = f"[{int(time() - start_epoch)} seconds] (lr = {current_lr:.2e}) Epoch [{e+1:02d}/{n_epochs}]: Train Loss = {epoch_loss:.4f} (grad = {epoch_grad:.3f})"
            

            if val_dataset!=None:
                self.model.eval()
                target_val, pred_val, loss_val = self.predict(val_dataset)
                val_f1 = f1_score(target_val, pred_val, average='macro')
                val_loss_list.append(loss_val)
                msg_perf += f" | Validation Macro F1 = {val_f1*100:.2f}"

                if val_f1 > best_val_f1:
                    ea_counter = ea_epoch
                    best_val_f1 = val_f1
                    self.best_model = self.model.state_dict()
                    msg_perf += " (best model!)"
                else:
                    ea_counter -= 1


            if use_scheduler:
                scheduler.step()

            if verbose:
                print(msg_perf)

            if ea_counter == 0:
                if verbose:
                    print("Early Stopping!")
                break

            

        if val_dataset==None:
            self.best_model = self.model.state_dict()      

        if self.save:
            torch.save(self.model.state_dict(), os.path.join(self.path, self.model_name))


        return {"train_loss": train_loss_list, "val_loss":val_loss_list}

    def predict(self, test_data, batch_size=32):

        #self.model.load_state_dict(self.best_model)
        self.model.eval()

        loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

        pred, target, logit = [], [], []
        loss = 0

        with torch.no_grad():

            for (data, _, _, label) in loader:


                label = label.to(self.device)
                for ch in data:
                    data[ch] = data[ch].to(self.device)


                out = self.model(**data)
                loss += F.cross_entropy(out["pred"], label).item()/len(loader)

                logit.append(out["pred"].cpu().numpy())

                pred.append(out["pred"].argmax(dim=-1).cpu().numpy())
                target.append(label.cpu().numpy())
      
        
        logit = np.concatenate(logit)
        prob = np.exp(logit)/np.sum(np.exp(logit), axis=1, keepdims=True)

        return np.concatenate(target), np.concatenate(pred), loss
    

