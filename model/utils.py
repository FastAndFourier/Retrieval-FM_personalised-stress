
"""
from https://github.com/CRISTAL-3DSAM/WER-SSL/blob/main/models/tcn.py

"""

import random
import numpy as np

import torch
import torch.nn as nn
#from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils import weight_norm
import torch.nn.functional as F

from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


from scipy import interpolate

from typing import List

REF_SR = 4
KEMOCON_SR = {"acc_x":32, "acc_y":32, "acc_z":32, "eda":4, "bvp":64, "temp":4, "arousal":4, "valence":4}


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, targets):
        log_p = F.log_softmax(logits, dim=-1)
        ce = F.nll_loss(log_p, targets, weight=self.weight, reduction="none")
        p_t = torch.exp(-ce)
        return ((1 - p_t) ** self.gamma * ce).mean()


def jittering(x, sigma=0.03):
    """
    Add random noise to the time series
    Args:
        x: (B, C, L) numpy array
        sigma: standard deviation of noise
    """
    noise = np.random.randn(*x.shape) * sigma
    return x + noise


def scaling(x, sigma=0.1):
    """
    Multiply time series by random scalar
    Args:
        x: (B, C, L) numpy array
        sigma: standard deviation of scaling factor
    """
    B, C, L = x.shape
    factor = np.random.randn(B, C, 1) * sigma + 1.0
    return x * factor


def time_warp(x, sigma=0.2, knot=4):
    """
    Randomly warp the time axis
    Args:
        x: (B, C, L) numpy array
        sigma: standard deviation of warping
        knot: number of warping knots
    """
    B, C, L = x.shape
    
    time_stamps = np.arange(L)
    warped_series = np.zeros_like(x)
    
    for i in range(B):
        # Random warping factors at knots
        warp_factors = np.random.randn(knot) * sigma + 1.0
        warp_factors = np.clip(warp_factors, 0.5, 2.0)
        
        # Create warped time points
        knot_positions = np.linspace(0, L-1, knot)
        cumulative = np.cumsum(warp_factors)
        
        # Interpolate warping across time
        f = interpolate.interp1d(knot_positions, cumulative, kind='linear', fill_value='extrapolate')
        warped_time = f(time_stamps)
        
        # Normalize to [0, L-1]
        warped_time = (warped_time - warped_time[0]) / (warped_time[-1] - warped_time[0]) * (L - 1)
        warped_time = np.clip(warped_time, 0, L-1)
        
        # Interpolate each channel
        for c in range(C):
            f = interpolate.interp1d(time_stamps, x[i, c, :], kind='linear', fill_value='extrapolate')
            warped_series[i, c, :] = f(warped_time)
    
    return warped_series


def window_slice(x, reduce_ratio=0.9):
    """
    Randomly slice a window from the time series
    Args:
        x: (B, C, L) numpy array
        reduce_ratio: ratio of original length to keep
    """
    B, C, L = x.shape
    target_len = int(L * reduce_ratio)
    
    sliced = np.zeros_like(x)
    
    for i in range(B):
        start = np.random.randint(0, L - target_len + 1)
        window = x[i, :, start:start + target_len]
        
        # Interpolate back to original length
        for c in range(C):
            f = interpolate.interp1d(np.arange(target_len), window[c, :], kind='linear')
            sliced[i, c, :] = f(np.linspace(0, target_len-1, L))
    
    return sliced


def magnitude_warp(x, sigma=0.2, knot=4):
    """
    Warp the magnitude of the time series
    Args:
        x: (B, C, L) numpy array
        sigma: standard deviation of warping
        knot: number of warping knots
    """
    B, C, L = x.shape
    
    warped = np.zeros_like(x)
    
    for i in range(B):
        for c in range(C):
            # Random magnitude factors at knots
            knot_positions = np.linspace(0, L-1, knot)
            warp_factors = np.random.randn(knot) * sigma + 1.0
            
            # Interpolate warping across time
            f = interpolate.interp1d(knot_positions, warp_factors, kind='cubic', fill_value='extrapolate')
            smooth_warp = f(np.arange(L))
            
            warped[i, c, :] = x[i, c, :] * smooth_warp
    
    return warped


def rotation(x):
    """
    Rotate time series (flip along time axis)
    Args:
        x: (B, C, L) numpy array
    """
    return np.flip(x, axis=2).copy()


def permutation(x, n_segments=4):
    """
    Randomly permute segments of the time series
    Args:
        x: (B, C, L) numpy array
        n_segments: number of segments to divide and permute
    """
    B, C, L = x.shape
    segment_len = L // n_segments
    
    permuted = np.zeros_like(x)
    
    for i in range(B):
        # Generate random permutation
        perm = np.random.permutation(n_segments)
        
        for seg_idx, new_pos in enumerate(perm):
            start_old = seg_idx * segment_len
            end_old = start_old + segment_len if seg_idx < n_segments - 1 else L
            
            start_new = new_pos * segment_len
            end_new = start_new + segment_len if new_pos < n_segments - 1 else L
            
            # Handle different segment lengths
            actual_len = min(end_old - start_old, end_new - start_new)
            permuted[i, :, start_new:start_new + actual_len] = x[i, :, start_old:start_old + actual_len]
    
    return permuted

def augment_multimodal_batch(data_dict, p_aug):
    """
    Apply augmentation to multimodal data dictionary
    Args:
        data_dict: dict of numpy arrays with shape (B, L) or (B, C, L)
        p_aug: probability of applying augmentation
    Returns:
        dict of augmented numpy arrays
    """
    augmented_dict = {}
    
    for modality, data in data_dict.items():
        if np.random.rand() < p_aug:
            # Add channel dimension if needed (B, L) -> (B, 1, L)
            if data.ndim == 2:
                data = data[:, np.newaxis, :]
                squeeze_after = True
            else:
                squeeze_after = False
            
            # Randomly choose augmentation
            aug_type = np.random.randint(0, 2)
            
            if aug_type == 0:
                data = jittering(data, sigma=0.05)
            elif aug_type == 1:
                data = scaling(data, sigma=0.1)
            elif aug_type == 2:
                data = time_warp(data, sigma=0.2, knot=4)
            # elif aug_type == 3:
            #     data = window_slice(data, reduce_ratio=0.9)
            # else:
            #     data = magnitude_warp(data, sigma=0.2, knot=4)
            
            # Remove channel dimension if it was added
            if squeeze_after:
                data = data.squeeze(1)
        
        augmented_dict[modality] = data
    
    return augmented_dict


def augment_collate_fn(batch, p_aug):

    """
    Custom collate function for SupervisedDataset
    
    Args:
        batch: list of tuples from __getitem__
               Each tuple is (data, context, user, label) or (data, context, user, label, index)
        augment: whether to apply augmentation
        p_aug: probability of applying augmentation
    
    Returns:
        Dictionary with batched tensors
    """
    # Check if batch includes index
    has_index = len(batch[0]) == 5
    
    # Separate components
    if has_index:
        data_list, context_list, user_list, label_list, index_list = zip(*batch)
    else:
        data_list, context_list, user_list, label_list = zip(*batch)
    
    # Get modalities from first sample
    modalities = data_list[0].keys()
    
    # Stack data for each modality
    batched_data = {}
    for modality in modalities:
        # Convert tensors to numpy for augmentation
        modality_data = torch.stack([d[modality] for d in data_list]).numpy()  # (B, L) or (B, C, L)
        batched_data[modality] = modality_data
    
    # Apply augmentation if needed
    batched_data = augment_multimodal_batch(batched_data, p_aug)
    
    # Convert back to tensors
    for modality in modalities:
        batched_data[modality] = torch.from_numpy(batched_data[modality]).float()
    
    # Stack other components
    context = torch.stack(context_list)  # (B, n_modalities, L)
    user = torch.stack(user_list).squeeze(-1)  # (B,)
    label = torch.stack(label_list)  # (B,)
    

    if has_index:
        index = torch.from_numpy(np.array(index_list))
        return batched_data, context, user, label, index
    else:
        return batched_data, context, user, label

class Permute(nn.Module):

    def __init__(self, *dims):

        super(Permute, self).__init__()

        self.dims = dims

    def forward(self, x):
        
        return x.permute(*self.dims)

class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, use_batchnorm=False, dropout=0.2):
        super(TemporalBlock, self).__init__()
        # output shape:(batch_size, n_outputs, seq_len + padding)
        # padding: add (k-1)*d 0 before and after seq

        self.use_batchnorm = use_batchnorm

        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))

        # Delete padding after seq
        self.chomp1 = Chomp1d(padding)
        
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.permute = Permute(0,2,1)

        if self.use_batchnorm:
            self.bn1 = nn.LayerNorm(n_outputs)
            self.bn2 = nn.LayerNorm(n_outputs)
            self.net = nn.Sequential(self.conv1, self.chomp1, self.permute, self.bn1, self.permute, self.relu1, self.dropout1,
                                     self.conv2, self.chomp2, self.permute, self.bn2, self.permute, self.relu2, self.dropout2)
        else:
            self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                    self.conv2, self.chomp2, self.relu2, self.dropout2)

        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None

        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, use_batchnorm=False, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, use_batchnorm=use_batchnorm, dropout=dropout)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
    


def get_masking(x:torch.Tensor):

    mask = (x.sum(dim=1)!=0).long()
    mask = mask.to(x.device)


    return mask




class NTXEntLoss(nn.Module):

    def __init__(self, temperature=1, target_user=None):
        super(NTXEntLoss, self).__init__()

        self.temperature = temperature
        self.target_user = target_user


    def forward(self, embedding:torch.Tensor, user:torch.Tensor):

        normalized_embedding = embedding/torch.norm(embedding, p=2, dim=1, keepdim=True)

        

        similarity = normalized_embedding@normalized_embedding.T/self.temperature
        loss = 0

        for i, target in enumerate(user):
                
            if (self.target_user!=None) & (self.target_user==target):
                pass

            user_idx = np.argwhere((user==target).cpu().numpy()).ravel()
            pidx = np.random.choice(np.setdiff1d(user_idx.copy(), i), 1)
            idx = np.setdiff1d(np.arange(len(user)), user_idx)
            idx = np.concatenate((idx, pidx))

            sample_loss = torch.exp(similarity[i, pidx])/torch.sum(torch.exp(similarity[i, idx]))
            sample_loss = -torch.log(sample_loss)


            loss += sample_loss

        return loss/len(user)


class ModifiedClassificationHead(nn.Module):
    def __init__(
        self,
        n_channels: int = 1,
        d_model: int = 768,
        n_classes: int = 2,
        head_dropout: int = 0.1,
        reduction: str = "concat",
    ):
        super().__init__()
        self.dropout = nn.Dropout(head_dropout)
        if reduction == "mean":
            self.linear = nn.Linear(d_model, n_classes)
        elif reduction == "concat":
            self.linear = nn.Linear(n_channels * d_model, n_classes)
        else:
            raise ValueError(f"Reduction method {reduction} not implemented. Only 'mean' and 'concat' are supported.")

    def forward(self, x, input_mask: torch.Tensor = None):
        x = torch.sum(x, dim=1)/input_mask.sum(dim=1).unsqueeze(-1)
        x = self.dropout(x)
        y = self.linear(x)
        return y
    





def extract_moment_embedding(
        dataset, moment, device:str="cuda",
        from_context:bool=False, normalize:bool=False,
        scaler:object=None, modalities:List=["eda", "temp", "bvp"],
        channel_pool:str="mean"   # "mean" → (N, D)  |  "concat" → (N, C*D)
    ):
    """
    channel_pool="mean"   : default — MOMENT averages over channels internally → (N, D)
    channel_pool="concat" : per-channel embeddings concatenated            → (N, C*D)
    """
    embedding = []

    batch = np.array_split(np.arange(len(dataset)), int(len(dataset)/min(len(dataset),128)))

    for i in tqdm(range(len(batch))):

        batch_idx = batch[i]

        if from_context:
            sample = dataset.context[batch_idx]
        else:
            sample = np.array([v[batch_idx] for k, v in dataset.data.items() if k in modalities]).transpose(1, 0, 2)

        batch_signal = np.zeros((sample.shape[:-1] + (512,)))

        for s in range(len(sample)):
            idx_pad = np.argwhere(np.sum(sample[s], axis=0)==0).ravel()
            if len(idx_pad) != 0:
                x_signal = sample[s, :, :idx_pad[0]]
            else:
                x_signal = sample[s]
            batch_signal[s] = F.interpolate(torch.tensor(x_signal, dtype=torch.float).unsqueeze(0), size=512, mode='linear', align_corners=False).numpy()

        batch_signal = torch.from_numpy(batch_signal).float().to(device)

        with torch.no_grad():
            if channel_pool == "concat":
                # reduction="none" → (B, C, P, D); mean over patches → (B, C, D); flatten → (B, C*D)
                emb = moment.forward(x_enc=batch_signal, reduction="none").embeddings  # (B, C, P, D)
                emb = emb.mean(dim=2).reshape(len(batch_idx), -1).cpu().numpy()        # (B, C*D)
            else:
                # default reduction: MOMENT averages channels → (B, D)
                emb = moment.forward(x_enc=batch_signal).embeddings.cpu().numpy()      # (B, D)

        embedding.append(emb)

    dataset.embedding = np.concatenate(embedding)

    if normalize:
        if scaler is None:
            scaler = StandardScaler().fit(dataset.embedding)
        dataset.embedding = scaler.transform(dataset.embedding)
        return scaler
    else:
        return None


def extract_hubert_embedding(dataset, hubert, device:str="cuda",
        from_context:bool=False, normalize:bool=False,
        scaler:object=None, modalities:List=["eda", "temp", "bvp"],
        channel_pool:str="concat"  # "concat" → (N, C*D)  |  "mean" → (N, D)
    ):
    """
    channel_pool="concat" : default — per-channel embeddings concatenated → (N, C*D)
    channel_pool="mean"   : average across channels                       → (N, D)
    """
    embedding = []

    batch = np.array_split(np.arange(len(dataset)), int(len(dataset)/min(len(dataset),32)))

    hubert.eval()

    for i in tqdm(range(len(batch))):

        batch_idx = batch[i]

        if from_context:
            sample = dataset.context[batch_idx]
        else:
            sample = np.array([v[batch_idx] for k, v in dataset.data.items() if k in modalities]).transpose(1, 0, 2)

        B, C, T = sample.shape
        new_T = int(T * 100 / 4)

        batch_embeddings = []

        for c in range(C):
            signals = []
            for s in range(B):
                sig = sample[s, c]
                mask = (sig == 0) if sig.ndim == 1 else (np.sum(sig, axis=0) == 0)
                idx_pad = np.flatnonzero(mask)
                if len(idx_pad) != 0:
                    sig = sig[:idx_pad[0]]
                sig = torch.tensor(sig, dtype=torch.float).unsqueeze(0).unsqueeze(0)
                sig = F.interpolate(sig, size=new_T, mode='linear', align_corners=False).squeeze()
                signals.append(sig)

            signals = torch.stack(signals).to(device)  # (B, T)

            with torch.no_grad():
                out = hubert(signals).last_hidden_state  # (B, T', d)
                emb = out.mean(dim=1)                    # (B, d)

            batch_embeddings.append(emb.cpu())
            del signals, out, emb
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # stack → (B, C, d)
        batch_embeddings = torch.stack(batch_embeddings, dim=1)
        if channel_pool == "mean":
            batch_embeddings = batch_embeddings.mean(dim=1)   # (B, d)
        else:
            batch_embeddings = batch_embeddings.reshape(B, -1)  # (B, C*d)

        embedding.append(batch_embeddings.numpy())

    dataset.embedding = np.concatenate(embedding)

    if normalize:
        if scaler is None:
            scaler = StandardScaler().fit(dataset.embedding)
        dataset.embedding = scaler.transform(dataset.embedding)
        return scaler
    else:
        return None


def extract_chronos_embedding(dataset, pipeline, device:str="cuda",
        from_context:bool=False, normalize:bool=False,
        scaler:object=None, modalities:List=["eda", "temp", "bvp"],
        channel_pool:str="concat"  # "concat" → (N, C*D)  |  "mean" → (N, D)
    ):
    """
    channel_pool="concat" : default — per-channel embeddings concatenated → (N, C*D)
    channel_pool="mean"   : average across channels                       → (N, D)
    """
    embedding = []

    batch = np.array_split(np.arange(len(dataset)), int(len(dataset)/min(len(dataset),256)))

    for i in tqdm(range(len(batch))):

        batch_idx = batch[i]

        if from_context:
            sample = dataset.context[batch_idx]
        else:
            sample = np.array([v[batch_idx] for k, v in dataset.data.items() if k in modalities]).transpose(1, 0, 2)

        B, C, T = sample.shape

        # embed → list of B tensors; np.array → (B, C, T', D)
        raw = np.array(pipeline.embed(sample, context_length=T)[0])  # (B, C, T', D)
        # mean over time → (B, C, D)
        emb = raw.mean(axis=-2)

        if channel_pool == "mean":
            emb = emb.mean(axis=1)      # (B, D)
        else:
            emb = emb.reshape(B, -1)    # (B, C*D)

        embedding.append(emb)

    dataset.embedding = np.concatenate(embedding)

    if normalize:
        if scaler is None:
            scaler = StandardScaler().fit(dataset.embedding)
        dataset.embedding = scaler.transform(dataset.embedding)
        return scaler
    else:
        return None


def extract_user_embedding(dataset, model_type, model, device:str="cuda",
        from_context:bool=False, normalize:bool=False,
        scaler:object=None, modalities:List=["eda", "temp", "bvp"],
        channel_pool:str="concat"):

    if model_type == "moment":
        scaler = extract_moment_embedding(dataset, model, device, from_context, normalize, scaler, modalities, channel_pool)
    elif model_type == "hubert":
        scaler = extract_hubert_embedding(dataset, model, device, from_context, normalize, scaler, modalities, channel_pool)
    elif model_type == "chronos":
        scaler = extract_chronos_embedding(dataset, model, device, from_context, normalize, scaler, modalities, channel_pool)

    return scaler


## From https://github.com/AlanChou/Truncated-Loss/blob/master/TruncatedLoss.py 
class TruncatedLoss(nn.Module):

    def __init__(self, q=0.7, k=0.5, trainset_size=50000):
        super(TruncatedLoss, self).__init__()
        self.q = q
        self.k = k
        self.weight = torch.nn.Parameter(data=torch.ones(trainset_size, 1), requires_grad=False)
             
    def forward(self, logits, targets, indexes):
        p = F.softmax(logits, dim=1)
        Yg = torch.gather(p, 1, torch.unsqueeze(targets, 1))

        loss = ((1-(Yg**self.q))/self.q)*self.weight[indexes] - ((1-(self.k**self.q))/self.q)*self.weight[indexes]
        loss = torch.mean(loss)

        return loss

    def update_weight(self, logits, targets, indexes):
        p = F.softmax(logits, dim=1)
        Yg = torch.gather(p, 1, torch.unsqueeze(targets, 1))
        Lq = ((1-(Yg**self.q))/self.q)


        Lqk = np.repeat(((1-(self.k**self.q))/self.q), targets.size(0))
        Lqk = torch.from_numpy(Lqk).type(torch.cuda.FloatTensor)
        Lqk = torch.unsqueeze(Lqk, 1)
        

        condition = torch.gt(Lqk, Lq)
        self.weight[indexes] = condition.type(torch.cuda.FloatTensor)


def get_cosine_scheduler_with_warmup(
        optimizer,
        T_warmup=-1,
        T_max=-1,
        eta_min=0

    ):
    """
    Create cosine annealing scheduler with linear warmup
    """


    
    base_lr = optimizer.param_groups[0]['lr']
    eta_min_ratio = eta_min / base_lr  # LambdaLR multiplies by base_lr, so convert to ratio

    def lr_lambda(current_epoch):

        # Warmup phase: linear increase from 0 to 1
        if current_epoch < T_warmup:
            return (current_epoch + 1) / T_warmup

        # Cosine annealing phase
        progress = (current_epoch - T_warmup) / (T_max - T_warmup)
        cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
        return eta_min_ratio + (1 - eta_min_ratio) * cosine_decay
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    return scheduler



class PostProcessor:

    def __init__(self, embedding, max_D=None):

        self.embedding = embedding
        self.max_D = max_D

    @staticmethod
    def _participation_ratio(ev):
        return float(ev.sum() ** 2 / (ev ** 2).sum())

    def effective_dim(self) -> int:
        """Argmax of participation ratio over suffix eigenvalues (ABTT criterion)."""
        ev = self.pca.explained_variance_
        prs = [self._participation_ratio(ev[d:]) for d in range(len(ev))]
        return int(np.argmax(prs))

    def fit(self):

        self.mean_interp = np.mean(self.embedding, axis=0)
        if self.max_D == 0:
            return
        self.pca = PCA().fit(self.embedding - self.mean_interp)
        self.pca_comp = self.pca.components_
        if self.max_D is None:
            self.max_D = self.effective_dim()
            print(f"[PostProcessor] auto max_D = {self.max_D} (effective dim)")

    def transform(self, x):

        center_x = x - self.mean_interp
        if self.max_D == 0:
            return center_x
        out = center_x - (center_x@self.pca_comp[:self.max_D].T)@self.pca_comp[:self.max_D]
        return out
    
    def compute_isotropy(self, x):

        normalized = x / np.linalg.norm(x, axis=1, keepdims=True)
        cosine_sim = normalized @ normalized.T
        
        n = len(x)
        # Exclude diagonal
        mask = ~np.eye(n, dtype=bool)
        
        # Compute partition function
        Z = np.exp(cosine_sim[mask]).sum() / (n * (n - 1))
        
        # Isotropy score
        score = 1 / Z
        
        return score