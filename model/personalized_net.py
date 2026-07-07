import logging
from time import time
import os

import numpy as np

import torch.nn as nn
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import normalize

try:
    import faiss
    _FAISS_GPU = hasattr(faiss, "StandardGpuResources")
except ImportError:
    faiss = None
    _FAISS_GPU = False


def _topk_search(query_norm, embeddings_norm, k, force_cpu=False):
    """
    Inner-product top-k search.
    Uses faiss GPU when available (Linux), numpy otherwise (Mac CPU).
    Returns (distances, indices) each of shape (N_query, k).
    """
    if _FAISS_GPU and not force_cpu:
        try:
            d = embeddings_norm.shape[1]
            res   = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatIP(d))
            index.add(embeddings_norm)
            return index.search(query_norm, k)
        except RuntimeError:
            pass  # fall through to numpy
    # Pure numpy: cosine similarity via dot-product (inputs already L2-normed)
    sims = query_norm @ embeddings_norm.T               # (N_q, N_g)
    # argpartition gives top-k in arbitrary order; then sort within them
    part = np.argpartition(sims, -k, axis=1)[:, -k:]   # (N_q, k)
    rows = np.arange(len(sims))[:, None]
    top_sims = sims[rows, part]
    order    = np.argsort(-top_sims, axis=1)
    indices  = part[rows, order]
    distances = sims[rows, indices]
    return distances.astype(np.float32), indices


from momentfm import MOMENTPipeline
from perceiver_pytorch import Perceiver

from .utils import get_masking, augment_collate_fn, get_cosine_scheduler_with_warmup, FocalLoss
from load_dataset import SupervisedDataset

MODALITIES = ["acc", "eda", "bvp", "temp"]


from torch.autograd import Function

# Source: https://github.com/tadeephuy/GradientReversal/blob/master/gradient_reversal/functional.py
class GradientReversal(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.save_for_backward(x, alpha)
        return x
    
    @staticmethod
    def backward(ctx, grad_output):
        grad_input = None
        _, alpha = ctx.saved_tensors
        if ctx.needs_input_grad[0]:
            grad_input = - alpha*grad_output
        return grad_input, None
revgrad = GradientReversal.apply

class GradientReversalLayer(nn.Module):
    def __init__(self, alpha):
        super().__init__()
        self.alpha = torch.tensor(alpha, requires_grad=False)

    def forward(self, x):
        return revgrad(x, self.alpha)

class MomentPerceiver(nn.Module):

    def __init__(self, num_latent=32, dim_perceiver=128, depth=2, use_fourier_encoding=False,
                 cross_heads=1, latent_heads=8, cross_dim_head=64, latent_dim_head=64,
                 attn_dropout=0., ff_dropout=0., device="cuda", freeze_embedding=True):
        
        super(MomentPerceiver, self).__init__()

        self.embedding = MOMENTPipeline.from_pretrained(
            "AutonLab/MOMENT-1-base", 
            model_kwargs={'task_name': 'embedding'}
        ).to(device)

        self.embedding.init()

        if freeze_embedding:
            for param in self.embedding.parameters():
                param.requires_grad = False


        perceiver_in_dim = self.embedding.config.d_model
        self.hidden_dim = dim_perceiver


        self.perceiver = Perceiver(
            input_channels=perceiver_in_dim,
            input_axis=1,
            num_freq_bands=6,
            max_freq=10.,
            fourier_encode_data=use_fourier_encoding,
            depth=depth,
            num_latents=num_latent,
            latent_dim=dim_perceiver,
            cross_heads=cross_heads,
            latent_heads=latent_heads,
            cross_dim_head=cross_dim_head,
            latent_dim_head=latent_dim_head,
            num_classes=dim_perceiver,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            weight_tie_layers=False
        ).to(device)


    def forward(self, x:torch.Tensor):
        
        """

            INPUT:
                x : (bz, in_dim, in_seq_length)

            OUTPUT:
                out: (bz, num_latent, dim_perceiver)

            Computes the embedding using MOMENT and then process it with Perceiver
            MOMENT maps to (bz, channel, patch, d_model) which is reshaped to (bz, patch*channel, d_model)
            Perceiver maps to (bz, num_latent, dim_perceiver), with num_latent < patch*channel and dim_perceiver < d_model
        
        """

        with torch.no_grad():
            mask = get_masking(x)
            emb = self.embedding.forward(x_enc=x, reduction="none", input_mask=mask).embeddings
            bz, channel, patch, d_model = emb.shape
            emb = emb.reshape(bz, patch*channel, d_model) 
        
        out = self.perceiver(emb, return_embeddings=True)

        return {"emb" : out}


class PersonalizedEncoderConcat(nn.Module):

    def __init__(
            self, sample_encoder, user_encoder, 
            user_encoder_hidden_dim, hidden_dim, 
            dropout=0.2, adv_grl=False, n_user=-1
    ):
        super(PersonalizedEncoderConcat, self).__init__()

        self.sample_encoder = sample_encoder
        self.user_encoder = user_encoder

        self.fuse = nn.Sequential(
            nn.Linear(self.sample_encoder.hidden_dim +  user_encoder_hidden_dim, hidden_dim),
            nn.ReLU(), nn.Dropout(p=dropout)
        )

        self.res_layer = nn.Linear(self.sample_encoder.hidden_dim, hidden_dim)

        self.adv_grl = adv_grl
        if self.adv_grl:
            assert n_user>0, "When using GRL, make sure that the number of target user is > 0"
            self.adv_layer = nn.Sequential(
                GradientReversalLayer(alpha=1.),
                nn.Linear(user_encoder_hidden_dim, user_encoder_hidden_dim),
                nn.ReLU(),
                nn.Linear(user_encoder_hidden_dim, n_user)
            )



        self.hidden_dim = hidden_dim#self.sample_encoder.hidden_dim


    def forward(self, context, **sample):

        z_u = self.user_encoder(context)
        if z_u.dim() == 3:
            z_u = z_u.mean(dim=1)                       # (B, user_emb_dim)

        z_s = self.sample_encoder(**sample)             # (B, seq, d_model)
        z_s_pool = z_s.max(dim=1)[0]                   # (B, d_model)

        z_fused   = self.fuse(torch.cat([z_s_pool, z_u], dim=1))
        z_residual = F.relu(self.res_layer(z_s_pool) + z_fused)

        user_pred = self.adv_layer(z_u) if self.adv_grl else None

        return z_residual, z_u, z_s, user_pred
    

class PersonalizedEncoderAdd(nn.Module):

    def __init__(self, sample_encoder, user_encoder, user_encoder_hidden_dim, hidden_dim, dropout=0.2):
        super(PersonalizedEncoderAdd, self).__init__()

        self.sample_encoder = sample_encoder
        self.user_encoder = user_encoder

        assert self.sample_encoder.hidden_dim == user_encoder_hidden_dim, "Sample encoder and user encoder representations should be matching"

        self.fc_layer = nn.Linear(self.sample_encoder.hidden_dim, hidden_dim)
        self.hidden_dim = hidden_dim


    def forward(self, context, **sample):

        #context = F.normalize(context, dim=-1)

        if self.user_encoder != None:
            with torch.no_grad():
                z_u = self.user_encoder.transform(context)
                if not isinstance(z_u, torch.Tensor):
                    z_u = torch.from_numpy(z_u)
                z_u = z_u.to(context.device)
        else:
            z_u = context


        z_s = self.sample_encoder(**sample)

        z = torch.tanh(z_u)*0.1 + z_s

        z = self.fc_layer(z)

        return z, z_u

class LearnableGatedFusion(nn.Module):

    def __init__(self, sample_encoder, user_encoder, user_encoder_hidden_dim, hidden_dim, dropout):
        super(LearnableGatedFusion, self).__init__()

        self.sample_encoder = sample_encoder
        self.user_encoder = user_encoder


        self.user_dim = user_encoder_hidden_dim
        self.sample_dim = self.sample_encoder.hidden_dim

        self.fc1 = nn.Sequential(
            nn.Linear(self.sample_dim + self.user_dim, self.sample_dim),
            nn.GELU(), nn.Dropout(p=dropout)
        )

        self.alpha1 = nn.Parameter(torch.zeros(1))
        # self.alpha1 = nn.Parameter(torch.zeros(self.sample_encoder.hidden_dim))


        self.fc2 = nn.Sequential(
            nn.Linear(self.sample_dim, self.sample_dim),
            nn.GELU(),
            nn.Dropout(p=dropout)
        )

        #self.alpha2 = nn.Parameter(torch.zeros(self.sample_encoder.hidden_dim))
        self.alpha2 = nn.Parameter(torch.zeros(1))

        # self.norm = nn.LayerNorm(self.sample_encoder.hidden_dim)
        # self.proj = nn.Linear(self.sample_encoder.hidden_dim, hidden_dim)

        self.norm_pre = nn.LayerNorm(self.sample_dim)
        self.norm_post = nn.LayerNorm(self.sample_dim)

        self.proj = nn.Sequential(
            nn.Linear(self.sample_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout * 0.5)  # Lower dropout in final layer
        )

        self.hidden_dim = hidden_dim

    def forward(self, context, **sample):

        if self.user_encoder != None:
            with torch.no_grad():
                z_u = self.user_encoder.transform(context)
                if not isinstance(z_u, torch.Tensor):
                    z_u = torch.from_numpy(z_u)
                z_u = z_u.to(context.device)
        else:
            z_u = context


        z_s = self.sample_encoder(**sample)

        z_s = self.norm_pre(z_s)
        # z_u = self.norm_pre(z_u)

        z = z_s + F.tanh(self.alpha1)*self.fc1(torch.cat([z_s, z_u], dim=1))
        z = z + F.tanh(self.alpha2)*self.fc2(z)

        z = self.norm_post(z)

        out = self.proj(z)
        user_pred = None

        return out, z_u, user_pred


class PersonalizedCrossAttention(nn.Module):
    def __init__(
            self, sample_encoder, user_encoder, user_encoder_hidden_dim, 
            hidden_dim, n_heads=4, dropout=0.2, n_layers=1, n_block=2, 
            adv_grl=False, n_user=-1
    ):
        super(PersonalizedCrossAttention, self).__init__()

        self.sample_encoder = sample_encoder
        self.user_encoder = user_encoder


        if user_encoder_hidden_dim != hidden_dim:
            self.project_user = nn.Sequential(
                nn.Linear(user_encoder_hidden_dim, hidden_dim),
                nn.ReLU(), nn.Dropout(p=dropout)
            )

        if self.sample_encoder.hidden_dim != hidden_dim:
            self.project_sample = nn.Sequential(
                nn.Linear(self.sample_encoder.hidden_dim, hidden_dim),
                nn.ReLU(), nn.Dropout(p=dropout)
            )
        
        sa_list, ca_list = [], []

        for _ in range(n_block):

            ca_layer = nn.TransformerDecoderLayer(
                d_model=hidden_dim, 
                nhead=n_heads, 
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True
            )

            ca_block = nn.TransformerDecoder(ca_layer, num_layers=n_layers)
            ca_list.append(ca_block)

            sa_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim, 
                nhead=n_heads, 
                dim_feedforward=hidden_dim * 4, 
                dropout=dropout,
                batch_first=True
            )

            sa_block = nn.TransformerEncoder(sa_layer, num_layers=1)
            sa_list.append(sa_block)

        self.ca_decoder = nn.ModuleList(ca_list)
        self.sa_decoder = nn.ModuleList(sa_list)

        self.hidden_dim = hidden_dim

        self.adv_grl = adv_grl
        if self.adv_grl:
            assert n_user>0, "When using GRL, make sure that the number of target user is > 0"
            self.adv_layer = nn.Sequential(
                GradientReversalLayer(alpha=1.),
                nn.Linear(user_encoder_hidden_dim, user_encoder_hidden_dim),
                nn.ReLU(),
                nn.Linear(user_encoder_hidden_dim, n_user)
            )



        

    def forward(self, context, **sample):
        with torch.no_grad():
            z_u = self.user_encoder(context)  # [B, num_latents, user_hidden_dim]
        
        z_s = self.sample_encoder(**sample)   # [B, seq_len, sample_hidden_dim]

        if hasattr(self, "project_sample"):
            z_s_proj = self.project_sample(z_s)
        else:
            z_s_proj = z_s
        
        if hasattr(self, "project_user"):
            z_u_proj = self.project_user(z_u)
        else:
            z_u_proj = z_u

        z_s_proj_0 = z_s_proj

        for n in range(len(self.ca_decoder)):
            # TransformerDecoder with cross-attention
            z_fused = self.ca_decoder[n](tgt=z_s_proj, memory=z_u_proj)
            z_s_proj = self.sa_decoder[n](z_fused)

        
        
        # Add residual connection (important!)
        # z_fused = z_s_proj + z_s_proj_0  # [B, seq_len, hidden_dim]
        
        # Pool over sequence dimension
        z_pool = torch.max(z_fused, dim=1)[0]  # [B, hidden_dim]

        if self.adv_grl:
            user_pred = self.adv_layer(torch.mean(z_u, axis=1))
        else:
            user_pred = None
        
        return z_pool, z_u, user_pred


class GatedCrossAttention(nn.Module):
    def __init__(
        self, sample_encoder, user_encoder, user_encoder_hidden_dim, 
        hidden_dim, n_heads=4, dropout=0.2,
    ):
        super().__init__()
        

        self.sample_encoder = sample_encoder
        self.user_encoder = user_encoder


        if user_encoder_hidden_dim != hidden_dim:
            self.project_user = nn.Sequential(
                nn.Linear(user_encoder_hidden_dim, hidden_dim),
                #nn.ReLU(), nn.Dropout(p=dropout)
            )

        if self.sample_encoder.hidden_dim != hidden_dim:
            self.project_sample = nn.Sequential(
                nn.Linear(self.sample_encoder.hidden_dim, hidden_dim),
                #nn.ReLU(), nn.Dropout(p=dropout)
            )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim*4, bias = False),
            nn.GELU(),
            nn.Linear(hidden_dim*4, hidden_dim, bias = False)
        )
        
        # Single learned gate parameter (initialized near 0)
        self.gate = nn.Sequential(
            nn.Linear(self.user_encoder.input_dim, 2),
            nn.Sigmoid()
        )
        #nn.Parameter(torch.zeros(2, 1, 1, hidden_dim))
        

        self.hidden_dim = hidden_dim
        
    def forward(self, context, **sample):

        with torch.no_grad():
            z_u = self.user_encoder(context)  # [B, num_latents, user_hidden_dim]
        
        z_s = self.sample_encoder(**sample)   # [B, seq_len, sample_hidden_dim]

        if hasattr(self, "project_sample"):
            z_s_proj = self.project_sample(z_s)
        else:
            z_s_proj = z_s
        
        if hasattr(self, "project_user"):
            z_u_proj = self.project_user(z_u)
        else:
            z_u_proj = z_u

        
        attn_out, _ = self.cross_attention(
            query=z_s_proj,
            key=self.norm(z_u_proj),
            value=self.norm(z_u_proj)
        )

        z_u_pool = torch.mean(context, dim=1)
        B, L, D = attn_out.size()
        alpha = self.gate(z_u_pool).view(2, B, 1, 1).expand(-1, -1, L, D)

   
        z = z_s_proj + torch.tanh(alpha[0]) * attn_out

        z = z + torch.tanh(alpha[1]) * self.ffn(z)

        
        z_pool = torch.max(z, dim=1)[0]  # [B, hidden_dim]
        
        return z_pool, z_u, None




class SetExtractor:

    def __init__(self, ds:SupervisedDataset, K:int=20, device:str="cpu"):

        self.ds = ds
        self.K = K
        self.device = device

        #self.norm_embedding = ds.embedding/np.linalg.norm(ds.embedding, ord=2, axis=1, keepdims=True)
        #self.sim_matrix = 1-pairwise_distances(norm_pooled_embedding, metric="cosine")


    def random_sampling(self, user:int, pool:bool=True):
        
        """
            user: int --> User to pool a set from        
            
            Randomly samples a set of chunk for a given user and return average pool
        """
    
        user_data = self.ds.embedding[self.ds.user==user]
        user_set = user_data[np.random.permutation(len(user_data))[:self.K]]


        return np.mean(user_set, axis=0) if pool else user_set
    

    def topk_sampling(self, query, embedding, force_cpu=False):
        embeddings_norm = normalize(embedding, axis=1, norm='l2').astype('float32')
        query_norm      = normalize(query,     axis=1, norm='l2').astype('float32')

        distances, indices = _topk_search(query_norm, embeddings_norm, self.K + 1, force_cpu=force_cpu)

        return distances[:, 1:], indices[:, 1:]

    def diverse_retrieval(self, query, embedding, lambda_diversity=0.2):

  
        initial_candidates = min(5 * self.K, len(embedding))
        
        embeddings_norm = normalize(embedding, axis=1, norm='l2').astype('float32')
        query_norm      = normalize(query,     axis=1, norm='l2').astype('float32')

        candidate_sims, candidate_indices = _topk_search(query_norm, embeddings_norm, initial_candidates + 1)
        
        # Exclude self
        candidate_sims = candidate_sims[0][1:]
        candidate_indices = candidate_indices[0][1:]
        
        # Get candidate embeddings
        candidate_embs = embedding[candidate_indices]
        
        # STEP 2: Greedy diverse selection
        selected_local = []
        selected_embs = []
        
        for i in range(min(self.K, len(candidate_indices))):
            if i == 0:
                scores = candidate_sims.copy()
            else:
                # Compute diversity
                selected_embs_array = np.array(selected_embs)
                similarities_to_selected = np.dot(candidate_embs, selected_embs_array.T)
                distances_to_selected = 1.0 - similarities_to_selected
                min_distances = distances_to_selected.min(axis=1)
                
                # Combined score
                scores = (lambda_diversity * candidate_sims + 
                         (1 - lambda_diversity) * min_distances)
            
            # Mask already selected
            scores[selected_local] = -np.inf
            
            # Select best
            best_local = scores.argmax()
            selected_local.append(best_local)
            selected_embs.append(candidate_embs[best_local])
        
        # Convert to global indices
        selected_global = candidate_indices[selected_local]
        final_scores = scores[selected_local]
        
        return final_scores, selected_global
    

    def similarity_sampling(
            self, embedding:np.ndarray, user:str="10", 
            min_margin:float=0.3, max_margin:float=0.7,
            temperature=None,
            user_only:bool=False, pool:bool=False,
            out_embedding_list=None, embedding_list=None,

    ):


        norm_emb = embedding[np.newaxis]/(np.linalg.norm(embedding, ord=2) + 1e-8)

        

        if embedding_list is not None:
            embeddings = embedding_list
            idx = np.arange(len(embedding_list))
        else:
            embeddings = self.ds.embedding
            if user_only:
                idx = np.argwhere(self.ds.user == user).ravel()
            else:
                idx = np.arange(len(self.ds))

    

        norm_embeddings = embeddings/np.linalg.norm(embedding_list, ord=2, axis=1, keepdims=True)


        if "cuda" in self.device:
            norm_emb_gpu = torch.from_numpy(norm_emb).to(self.device)
            norm_embeddings_gpu = torch.from_numpy(norm_embeddings).to(self.device)
            sim = (norm_emb_gpu@norm_embeddings_gpu[idx].T)[0].cpu().numpy()
   
        min_percentile = np.quantile(sim, q=min_margin)
        max_percentile = np.quantile(sim, q=max_margin)

        # Margin
        #idx_margin = idx[(sim >= min_margin) & ((sim <= max_margin))]

        idx_margin = idx[(sim >= min_percentile) & ((sim <= max_percentile))] 
       
        

        if len(idx_margin)==0:
            # if no sample within the margin, return the embedding
            idx_set = idx[abs(1 - sim[idx_margin])>1e-4]
            set_data = np.repeat(embedding[np.newaxis], repeats=self.K, axis=0)
            return set_data, idx_set

        # # Removing the query embedding
        # idx_margin = idx_margin[abs(1 - sim[idx_margin])>1e-4]
        
        


        #idx_margin[np.argsort(sim[idx_margin])][::-1][:self.K]

        if out_embedding_list is None:
            out_embedding_list = embeddings[idx]

    
        if temperature!=None:
            logits = sim[idx_margin]/temperature
            weights = np.exp(logits)/np.sum(np.exp(logits))
            weights = torch.from_numpy(weights)
            idx_set = idx_margin[torch.multinomial(weights, num_samples=self.K).detach().cpu().numpy()]
        else:
            idx_set = np.random.permutation(idx_margin)[:self.K]
        

        set_data = out_embedding_list[idx_set]

        
        if pool:
            return np.mean(set_data, axis=0), idx_set
        else:
            
            if len(idx_set) != self.K:
                set_data = np.concatenate((set_data, np.zeros(((self.K - len(idx_set),) + set_data.shape[1:]))))
            return set_data, idx_set
        

class UserEmbeddingProj(nn.Module):

    def __init__(self, input_dim:int, embed_dim: int, p:float=0.3):
        super().__init__()

        self.proj = nn.Linear(input_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(p=p)

    def transform(self, x: torch.Tensor):

        z = self.proj(x)
        out = self.drop(z)#out = self.norm(z)

        return out


class SelfAttentionPooling(nn.Module):
    def __init__(self, input_dim: int, embed_dim: int, num_heads: int = 4, 
                 dropout: float = 0.2, pool_type: str = "query"):
        super().__init__()
        
        # IMPROVEMENT 1: Handle dimension mismatch gracefully
        self.needs_projection = (input_dim != embed_dim)
        if self.needs_projection:
            self.proj = nn.Linear(input_dim, embed_dim)
        else:
            self.proj = nn.Identity()  # No-op if dims match
        
        # IMPROVEMENT 2: Pre-normalization (modern Transformer style)
        self.pre_norm = nn.LayerNorm(embed_dim)
        
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # IMPROVEMENT 3: Post-attention feed-forward (optional but helps)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.post_norm = nn.LayerNorm(embed_dim)
        
        if pool_type == "query":
            self.query_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            nn.init.xavier_normal_(self.query_token)
        
        self.pool_type = pool_type

    def transform(self, x: torch.Tensor):
        if x.dim() == 2:
            x = x.unsqueeze(0)
        
        # Simple projection (sufficient!)
        x = self.proj(x)
        
        # Pre-norm (stabilizes training)
        x = self.pre_norm(x)
        
        if self.pool_type == "query":
            query = self.query_token.expand(x.size(0), -1, -1)
            pooled, _ = self.attn(query=query, key=x, value=x)
            pooled = pooled.squeeze(1)
        else:
            # Self-attention with residual
            attn_out, _ = self.attn(x, x, x)
            x = x + self.dropout(attn_out)
            
            # Optional FFN with residual
            x = x + self.dropout(self.ffn(self.post_norm(x)))
            
            pooled = x.mean(dim=1)
        
        return pooled

class SetPerceiver(nn.Module):

    def __init__(
            self, input_dim: int, embed_dim: int, 
            num_latent:int=8, dropout:float=0.2,
            depth:int=4, n_latent_head: int=8
    ):
        super().__init__()

        self.perceiver = Perceiver(

            num_latents=num_latent,
            latent_dim=embed_dim,
            depth=depth,
            self_per_cross_attn=2,

            input_channels=input_dim,
            input_axis=1,

            cross_heads=1,
            latent_heads=n_latent_head,

            attn_dropout=dropout,
            ff_dropout=dropout,
            weight_tie_layers=True,

            fourier_encode_data=True,
            num_freq_bands=6,
            max_freq=10.0,

            final_classifier_head=False
            

            # depth=4,
            # num_freq_bands=6,
            # max_freq=10.,
            # input_channels=input_dim,
            # latent_dim=embed_dim,
            # num_latents=num_latent,
            # input_axis=1,
            # weight_tie_layers=True,
            # final_classifier_head=False,
            # attn_dropout=dropout,
            # ff_dropout=dropout
        )

    def forward(self, x:torch.Tensor):

        return self.perceiver(x, return_embeddings=True)


class SimpleAttentionPooling(nn.Module):
    """
    Ultra-lightweight attention pooling
    
    Parameters: ~10K (5000× fewer than Perceiver!)
    
    Simple but effective for set aggregation
    """
    
    def __init__(self, input_dim=1024, output_dim=256, num_outputs=16,
                 dropout=0.1):
        """
        Args:
            input_dim: MOMENT embedding dimension
            output_dim: output dimension
            num_outputs: number of output tokens (like num_latents)
            dropout: dropout rate
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_outputs = num_outputs
        
        # Learnable query vectors
        self.queries = nn.Parameter(torch.randn(num_outputs, output_dim))
        nn.init.xavier_normal_(self.queries)
        
        # Simple projection
        self.key_proj = nn.Linear(input_dim, output_dim)
        self.value_proj = nn.Linear(input_dim, output_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(output_dim)
    
    def forward(self, x):
        """
        Args:
            x: [B, K, input_dim]
        
        Returns:
            out: [B, num_outputs, output_dim]
        """
        B, K, _ = x.shape
        
        # Project inputs
        keys = self.key_proj(x)      # [B, K, output_dim]
        values = self.value_proj(x)  # [B, K, output_dim]
        
        # Expand queries for batch
        queries = self.queries.unsqueeze(0).expand(B, -1, -1)  # [B, num_outputs, output_dim]
        
        # Attention: queries attend to keys/values
        # Q: [B, num_outputs, output_dim]
        # K: [B, K, output_dim]
        # V: [B, K, output_dim]
        
        attention_scores = torch.bmm(queries, keys.transpose(1, 2))  # [B, num_outputs, K]
        attention_scores = attention_scores / (self.output_dim ** 0.5)
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        out = torch.bmm(attention_weights, values)  # [B, num_outputs, output_dim]
        
        out = self.norm(out)
        
        return out

class LightweightSetTransformer(nn.Module):
    """
    Efficient set encoder using induced set attention
    
    Parameters: ~100K (vs 49M for Perceiver!)
    
    Based on "Set Transformer" (Lee et al., ICML 2019)
    """
    
    def __init__(self, input_dim=1024, output_dim=256, num_seeds=16, 
                 num_heads=4, dropout=0.1):
        """
        Args:
            input_dim: MOMENT embedding dimension (1024)
            output_dim: compressed dimension (256)
            num_seeds: number of learnable seed vectors (16)
            num_heads: attention heads (4)
            dropout: dropout rate
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_seeds = num_seeds
        
        # Learnable seed vectors (like Perceiver's latents but simpler)
        self.seeds = nn.Parameter(torch.randn(num_seeds, output_dim))
        nn.init.xavier_normal_(self.seeds)
        
        # Project input to output_dim
        self.input_projection = nn.Linear(input_dim, output_dim)
        
        # Induced Set Attention Block (seeds attend to inputs)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Self-attention on seeds
        self.self_attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Feed-forward
        self.ffn = nn.Sequential(
            nn.Linear(output_dim, output_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim * 2, output_dim)
        )
        
        # Layer norms
        self.norm1 = nn.LayerNorm(output_dim)
        self.norm2 = nn.LayerNorm(output_dim)
        self.norm3 = nn.LayerNorm(output_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Args:
            x: [B, K, input_dim] - K context embeddings
        
        Returns:
            out: [B, num_seeds, output_dim] - compressed representation
        """
        B, K, _ = x.shape
        
        # Project inputs to output_dim
        x_proj = self.input_projection(x)  # [B, K, output_dim]
        
        # Expand seeds for batch
        seeds = self.seeds.unsqueeze(0).expand(B, -1, -1)  # [B, num_seeds, output_dim]
        
        # Cross-attention: seeds attend to input contexts
        seeds_cross, _ = self.cross_attention(
            query=self.norm1(seeds),
            key=x_proj,
            value=x_proj
        )
        seeds = seeds + self.dropout(seeds_cross)
        
        # Self-attention: seeds refine themselves
        seeds_self, _ = self.self_attention(
            query=self.norm2(seeds),
            key=self.norm2(seeds),
            value=self.norm2(seeds)
        )
        seeds = seeds + self.dropout(seeds_self)
        
        # Feed-forward
        seeds = seeds + self.dropout(self.ffn(self.norm3(seeds)))
        
        return seeds

class MeanPoolUserEncoder(nn.Module):
    """
    Trivial user encoder: mean-pool K context embeddings then project.
    Output shape matches LightweightSetTransformer: (B, output_dim).
    """

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        """
        Args:
            x: (B, K, input_dim)
        Returns:
            (B, output_dim)
        """
        return self.proj(x.mean(dim=1))


class IdentityWrapper(nn.Module):

    def __init__(self):
        super().__init__()
        pass

    def transform(self,x):
        return x

    def forward(self,x):
        return x

class IdentityEncoder(nn.Module):

    def __init__(self):
        super().__init__()
        pass

    def forward(self, **x):
        return list(x.values())[0]
    

def generate_prior(
        set_extractor, n_class, min_margin, max_margin,
        embedding, query_embedding, user, query_user, 
        label):
    


    prior_prob = []
    for idx in range(len(query_embedding)):

        _, idx_set = set_extractor.similarity_sampling(
            query_embedding[idx], query_user[idx], 
            user_only=False, pool=False,
            min_margin=min_margin, max_margin=max_margin,
            embedding_list=embedding
        )



        set_without_user = label[idx_set[user[idx_set]!=user[idx]]]
        p_set = np.array([len(np.argwhere(set_without_user==l)) for l in range(n_class)])
        prior_prob.append(p_set/len(idx_set))

    return np.array(prior_prob)
    


class Expert(nn.Module):
    """
    A single expert network for Mixture of Experts architecture.
    Takes CNN-LSTM output and produces predictions.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        """
        Args:
            input_dim: Dimension of CNN-LSTM output
            hidden_dim: Hidden dimension of expert network
            output_dim: Final output dimension (e.g., number of classes)
            dropout: Dropout probability
        """
        super(Expert, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
    
    def forward(self, x):
        """
        Args:
            x: Tensor of shape [batch_size, input_dim] (CNN-LSTM output)
        Returns:
            Tensor of shape [batch_size, output_dim]
        """
        return self.network(x)


class GatingNetwork(nn.Module):
    """
    Router/Gating network that uses user embeddings to select experts.
    """
    def __init__(self, user_emb_dim, num_experts, hidden_dim=64):
        """
        Args:
            user_emb_dim: Dimension of user embedding
            num_experts: Number of experts to route between
            hidden_dim: Hidden dimension of gating network
        """
        super(GatingNetwork, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(user_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_experts)
        )
    
    def forward(self, user_emb):
        """
        Args:
            user_emb: Tensor of shape [batch_size, user_emb_dim]
        Returns:
            gate_probs: Tensor of shape [batch_size, num_experts] (probabilities)
        """
        logits = self.network(user_emb)
        gate_probs = F.softmax(logits, dim=-1)
        return gate_probs


class MixtureOfExperts(nn.Module):
    """
    Complete MoE module that sits on top of CNN-LSTM.
    Uses user embeddings for routing.
    """
    # def __init__(self, input_dim, output_dim, user_emb_dim, num_experts=4, 
    #              expert_hidden_dim=128, top_k=2, dropout=0.1):
        
    def __init__(
            self, sample_encoder, user_encoder, 
            user_emb_dim, expert_hidden_dim, output_dim, 
            dropout=0.2, num_experts=4, top_k=2
    ):
        """
        Args:
            input_dim: Dimension of CNN-LSTM output
            output_dim: Final output dimension
            user_emb_dim: Dimension of user embedding
            num_experts: Number of expert networks
            expert_hidden_dim: Hidden dimension of each expert
            top_k: Number of experts to activate per input
            dropout: Dropout probability in experts
        """
        super(MixtureOfExperts, self).__init__()

        self.user_encoder = user_encoder
        self.sample_encoder = sample_encoder
        
        self.num_experts = num_experts
        self.top_k = top_k
        
        # Create multiple experts
        self.experts = nn.ModuleList([
            Expert(sample_encoder.hidden_dim, expert_hidden_dim, output_dim, dropout)
            for _ in range(num_experts)
        ])
        
        # Gating network for routing
        self.gating = GatingNetwork(user_emb_dim, num_experts)

        self.hidden_dim = output_dim
    
    # def forward(self, cnn_lstm_output, user_emb):
    #     """
    #     Args:
    #         cnn_lstm_output: Tensor of shape [batch_size, input_dim]
    #         user_emb: Tensor of shape [batch_size, user_emb_dim]
    #     Returns:
    #         final_output: Tensor of shape [batch_size, output_dim]
    #         gate_probs: Tensor of shape [batch_size, num_experts] (for analysis)
    #     """
    #     batch_size = cnn_lstm_output.size(0)
    def forward(self, context, **sample):

        if self.user_encoder != None:
            with torch.no_grad():
                z_u = self.user_encoder.transform(context)
                if not isinstance(z_u, torch.Tensor):
                    z_u = torch.from_numpy(z_u)
                z_u = z_u.to(context.device)
        else:
            z_u = context


        z_s = self.sample_encoder(**sample)
        
        # Get gating probabilities from user embedding
        gate_probs = self.gating(z_u)  # [batch_size, num_experts]
        
        # Select top-k experts
        top_k_probs, top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1)
        
        # Renormalize probabilities for selected experts
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        
        # Get predictions from all experts (could optimize to only compute top-k)
        expert_outputs = torch.stack([
            expert(z_s) for expert in self.experts
        ], dim=1)  # [batch_size, num_experts, output_dim]
        
        # Select and combine top-k expert outputs
        # Create mask for top-k experts
        mask = torch.zeros_like(gate_probs).scatter_(1, top_k_indices, 1.0)
        weighted_probs = gate_probs * mask
        weighted_probs = weighted_probs / (weighted_probs.sum(dim=-1, keepdim=True) + 1e-10)
        
        # Weighted combination
        z = torch.einsum('be,beo->bo', weighted_probs, expert_outputs)
        
        return z, z_u, None




class FilmBlock(nn.Module):

    def __init__(
            self, d_model, user_emb_dim, n_head, dropout
    ):
        super(FilmBlock, self).__init__()

        self.film_gen = nn.Sequential(
            nn.Linear(user_emb_dim, d_model * 2),  # Generate both γ and β
            nn.ReLU()  # Non-linearity helps
        )

        # Layer normalization (applied BEFORE FiLM)
        self.norm1 = nn.LayerNorm(d_model)
        
        # Self-attention
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_head,
            dropout=dropout,
            batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, z_user):

        """
            c: Pooled set of size (B, d_user)
            x: cnn-encoded fused signal of size (B, d_model)
        """

        film_params = self.film_gen(z_user)  # (B, 2*d_model)
        gamma, beta = film_params.chunk(2, dim=-1)  # Each (B, d_model)

        if x.dim() == 3:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)


        x_norm = self.norm1(x)
        x_modulated = gamma * x_norm + beta
        
        # Self-attention with residual
        attn_out, _ = self.mha(x_modulated, x_modulated, x_modulated)
        x = x + attn_out
        
        # FFN with residual
        x = x + self.ffn(self.norm2(x))

        

        return x



class PersonalizedEncoderFilm(nn.Module):
    def __init__(
            self, sample_encoder, user_encoder,
            user_encoder_hidden_dim, hidden_dim,
            dropout=0.2, adv_grl=False, n_user=-1
    ):
        super(PersonalizedEncoderFilm, self).__init__()

        self.sample_encoder = sample_encoder
        self.user_encoder = user_encoder

        d_model = self.sample_encoder.hidden_dim
        self.film_gen = nn.Linear(user_encoder_hidden_dim, d_model * 2)
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.res_layer = nn.Linear(d_model, hidden_dim)

        self.adv_grl = adv_grl
        if self.adv_grl:
            assert n_user > 0
            self.adv_layer = nn.Sequential(
                GradientReversalLayer(alpha=1.),
                nn.Linear(user_encoder_hidden_dim, user_encoder_hidden_dim),
                nn.ReLU(),
                nn.Linear(user_encoder_hidden_dim, n_user)
            )

        self.hidden_dim = hidden_dim

    def forward(self, context, **sample):
        z_u = self.user_encoder(context)
        if z_u.dim() == 3:
            z_u = z_u.mean(dim=1)                       # (B, user_emb_dim)

        z_s = self.sample_encoder(**sample)             # (B, seq, d_model)
        z_s_pool = z_s.max(dim=1)[0]                   # (B, d_model)

        film_params = self.film_gen(z_u)               # (B, 2*d_model)
        gamma, beta = film_params.chunk(2, dim=-1)     # Each (B, d_model)
        z_modulated = gamma * z_s_pool + beta          # (B, d_model)

        z_fused = self.output_proj(z_modulated)
        z_out = F.relu(self.res_layer(z_s_pool) + z_fused)

        user_pred = self.adv_layer(z_u) if self.adv_grl else None

        return z_out, z_u, z_s, user_pred


class PersonalizedEncoderSAFiLM(nn.Module):
    def __init__(
            self, sample_encoder, user_encoder,
            user_emb_dim, hidden_dim, d_model,
            n_heads, n_blocks, alpha, dropout,
            stop_gradient=True
    ):
        super(PersonalizedEncoderSAFiLM, self).__init__()

        self.sample_encoder = sample_encoder  # Your CNN + Transformer
        self.user_encoder = user_encoder  # Your SetTransformer
        self.stop_gradient = stop_gradient
        
        # Stack of FiLM blocks
        self.film_blocks = nn.ModuleList([
            FilmBlock(
                d_model=d_model,
                user_emb_dim=user_emb_dim,
                n_head=n_heads,
                dropout=dropout
            ) for _ in range(n_blocks)
        ])

        # Final projection
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.hidden_dim = hidden_dim
        self.alpha = alpha

    def forward(self, context, **sample):
        # Get user embedding
        z_user = self.user_encoder.forward(context)  # (B, num_latent, user_emb_dim)
        
        #Pool user embedding to single vector
        if z_user.dim() == 3:
            z_user = z_user.mean(dim=1)  # (B, user_emb_dim)
        
        # Get sample features
        z_sample = self.sample_encoder(**sample)  # (B, seq_len, d_model) or (B, d_model)
        z_sample_res = z_sample.max(dim=1)[0] if z_sample.dim() == 3 else z_sample

        z_sample_fuse = z_sample.detach() if self.stop_gradient else z_sample

        # Apply FiLM blocks
        for b, film_block in enumerate(self.film_blocks):
            z_sample_fuse = film_block(z_sample_fuse, z_user)

        # Pool both paths consistently
        if z_sample_fuse.dim() == 3:
            z_sample_fuse = z_sample_fuse.max(dim=1)[0]  # (B, d_model)
        

        # Residual from raw sample features: CNN trains via this path, FiLM path stays detached
        z_sample_fuse = z_sample_fuse + z_sample_res

        # Final projection
        z_out = self.output_proj(z_sample_fuse)


        
        
        return z_out, z_user, z_sample, None  # Match your interface      
        



class SoftPromptEncoder(nn.Module):

    def __init__(
        self, sample_encoder, user_encoder,
        transformer
    ):
        super(SoftPromptEncoder, self).__init__()

        self.sample_encoder = sample_encoder  # Your CNN + Transformer
        self.user_encoder = user_encoder  # Your SetTransformer

        self.transformer = transformer

        self.hidden_dim = transformer.hidden_dim

    def forward(self, context, **sample):

        z_user = self.user_encoder.forward(context)
        _, n_token, _ = z_user.shape
        z_sample = self.sample_encoder(**sample)

        z_condition = torch.cat([z_user, z_sample], dim=1)

        x = self.transformer(**{"input": z_condition})
        
        out = torch.mean(x[:,n_token:,:], dim=1)

        return out, z_user, None
        

class PersonalizedTrainer:

    def __init__(self, model, device, path_save="."):
        
        self.device = device
        self.model = model.to(device)
        self.best_model = self.model.state_dict()
        self.path = path_save

        if not os.path.isdir(self.path):
            os.mkdir(self.path)

        self.logger = logging.getLogger("expe-logger")


    def fit(
        self, train_dataset, val_dataset=None, n_epochs=100, batch_size=32,
        lr=0.001, weight_decay=1e-5, test_dataset=None, verbose=1,
        monitor_test=-1, user_loss=False, alpha_user_loss=0.1, p_aug=0.,
        use_scheduler=False, scheduler_params={},
        use_focal_loss=False, focal_gamma=2.0
    ):

        loader = DataLoader(train_dataset, batch_size=batch_size,
                            shuffle=True, num_workers=0,
                            collate_fn=lambda batch: augment_collate_fn(batch, p_aug))

        optimizer = torch.optim.AdamW(params=self.model.parameters(), lr=lr, weight_decay=weight_decay)

        if use_scheduler:
            if scheduler_params["warmup"]:
                scheduler = get_cosine_scheduler_with_warmup(optimizer, scheduler_params["T_warmup"], scheduler_params["T_max"], scheduler_params["eta_min"])
            else:
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, scheduler_params["T_max"], scheduler_params["eta_min"])

        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(train_dataset.label),
            y=train_dataset.label
        )

        if use_focal_loss:
            criterion = FocalLoss(gamma=focal_gamma)
        else:
            criterion = nn.CrossEntropyLoss()

        best_val_f1 = 0

        for e in range(n_epochs):

            epoch_loss = 0

            start_epoch = time()

            self.model.train()
            for (data, context, user, label) in loader:

                optimizer.zero_grad()

                context, label = context.to(self.device), label.to(self.device)
                for ch in data:
                    data[ch] = data[ch].to(self.device)


                out = self.model(context, **data)
                loss = criterion(out["pred"], label)

                if user_loss:
                    user = user.to(self.device)
                    u_loss = criterion(out["user"], user)
                    
                    loss += alpha_user_loss*u_loss
                    # print(user, torch.argmax(out["user"], dim=-1))
                    # input()
                


                loss.backward()

                optimizer.step()

                epoch_loss += loss.item()/len(loader)


            #print(f"[{int(time() - start_epoch)} seconds] Epoch [{e+1:02d}/{n_epochs}]: Loss = {epoch_loss:.4f}")
            
            msg_perf = f"[{int(time() - start_epoch)} seconds] Epoch [{e+1:02d}/{n_epochs}]: Train Loss = {epoch_loss:.4f}"
            

            if val_dataset!=None:
                self.model.eval()
                target_val, pred_val = self.predict(val_dataset)
                val_f1 = f1_score(target_val, pred_val, average='macro')

                msg_perf += f" | Validation Macro F1 = {val_f1*100:.2f}"

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    self.best_model = self.model.state_dict()
                    msg_perf += " (best model!)"

            if verbose == 1:
                print(msg_perf)

            if use_scheduler:
                scheduler.step()

            if (test_dataset is not None) and (monitor_test!=-1):

                self.model.eval()
                if e%monitor_test==0:
                    print()

                    target, pred = self.predict(train_dataset)
                    print(f"Train set performances epoch {e+1}")
                    print(f"Accuracy = {accuracy_score(target, pred)*100:.2f}")
                    print(f"F1-score = {f1_score(target, pred, average='macro')*100:.2f}")

                    self.logger.info(f"Train set performances epoch {e+1}")
                    self.logger.info(f"Accuracy = {accuracy_score(target, pred)*100:.2f}")
                    self.logger.info(f"F1-score = {f1_score(target, pred, average='macro')*100:.2f}")

                    target, pred = self.predict(test_dataset)
                    print(f"Held out performances epoch {e+1}")
                    print(f"Accuracy = {accuracy_score(target, pred)*100:.2f}")
                    print(f"F1-score = {f1_score(target, pred, average='macro')*100:.2f}")

                    self.logger.info(f"Held out performances epoch {e+1}")
                    self.logger.info(f"Accuracy = {accuracy_score(target, pred)*100:.2f}")
                    self.logger.info(f"F1-score = {f1_score(target, pred, average='macro')*100:.2f}")

                    print()

        if val_dataset==None:
            self.best_model = self.model.state_dict()      


        self.model.load_state_dict(self.best_model) 


    def save(self, fname):
        torch.save(self.model.state_dict(), os.path.join(self.path, f"{fname}.pth"))     
            


    def predict(self, test_data, batch_size=32):

        loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

        self.model.eval()

        pred, target = [], []


        with torch.no_grad():

            for (data, context, _, label) in loader:


                context, label = context.to(self.device), label.to(self.device)
                for ch in data:
                    data[ch] = data[ch].to(self.device)

                out = self.model(context, **data)

                pred.append(out["pred"].argmax(dim=-1).cpu().numpy())
                target.append(label.cpu().numpy())


        return np.concatenate(target), np.concatenate(pred)

    def predict_proba(self, test_data, batch_size=32):

        loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

        self.model.eval()

        logits, target = [], []

        with torch.no_grad():

            for (data, context, _, label) in loader:

                context, label = context.to(self.device), label.to(self.device)
                for ch in data:
                    data[ch] = data[ch].to(self.device)

                out = self.model(context, **data)

                logits.append(out["pred"].cpu().numpy())
                target.append(label.cpu().numpy())

        return np.concatenate(target), np.concatenate(logits)

        


    
        
class EnsembleTrainer(PersonalizedTrainer):

    def __init__(self, model, device, path_save="."):
        super().__init__(model, device, path_save)

    def fit(
        self, train_dataset, val_dataset=None, n_epochs=100, batch_size=32,
        lr=0.001, weight_decay=1e-5, test_dataset=None, verbose=1,
        monitor_test=-1, user_loss=False, alpha_user_loss=0.1, p_aug=0.,
        use_scheduler=False, scheduler_params={}, alpha_base=1, alpha_perso=1,
        alpha_mixed=0.,
        progressive_alpha=False, alpha_warmup=0.5,
        ema_alpha=False, ema_lambda=0.95,
        use_focal_loss=False, focal_gamma=2.0,
    ):

        loader = DataLoader(train_dataset, batch_size=batch_size,
                            shuffle=True, num_workers=0,
                            collate_fn=lambda batch: augment_collate_fn(batch, p_aug))

        optimizer = torch.optim.AdamW(params=self.model.parameters(), lr=lr, weight_decay=weight_decay)

        if use_scheduler:
            if scheduler_params["warmup"]:
                scheduler = get_cosine_scheduler_with_warmup(optimizer, scheduler_params["T_warmup"], scheduler_params["T_max"], scheduler_params["eta_min"])
            else:
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, scheduler_params["T_max"], scheduler_params["eta_min"])

        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(train_dataset.label),
            y=train_dataset.label
        )

        if progressive_alpha:
            alpha_warmup = int(alpha_warmup*n_epochs)

        

        if use_focal_loss:
            criterion = FocalLoss(gamma=focal_gamma)
        else:
            criterion = nn.CrossEntropyLoss()

        if ema_alpha:
            with torch.no_grad():
                data, context, user, label = next(iter(loader))
                context, label = context.to(self.device), label.to(self.device)
                for ch in data:
                    data[ch] = data[ch].to(self.device)
                out = self.model(context, **data)
                ema_perso = criterion(out["pred_perso"], label)
                ema_base = criterion(out["pred_base"], label)
                ema_mixed = criterion(out["pred"], label)

        best_val_f1 = 0

        for e in range(n_epochs):

            epoch_loss = 0

            start_epoch = time()

            self.model.train()
            for (data, context, user, label) in loader:

                optimizer.zero_grad()

                context, label = context.to(self.device), label.to(self.device)
                for ch in data:
                    data[ch] = data[ch].to(self.device)


                out = self.model(context, **data)
                loss_perso = criterion(out["pred_perso"], label)
                loss_base = criterion(out["pred_base"], label)


                loss_mixed = criterion(out["pred"], label)

                if ema_alpha:
                    loss = loss_perso / ema_perso + loss_base / ema_base
                    if alpha_mixed > 0.:
                        loss = loss + alpha_mixed * loss_mixed / ema_mixed
                else:
                    if progressive_alpha:
                        alpha = min(e/alpha_warmup, 1.0)
                        alpha_perso, alpha_base = alpha, (1-alpha)
                    loss = alpha_perso*loss_perso + alpha_base*loss_base
                    if alpha_mixed > 0.:
                        loss = loss + alpha_mixed * loss_mixed



                if user_loss:
                    user = user.to(self.device)
                    u_loss = criterion(out["user"], user)
                    
                    loss += alpha_user_loss*u_loss
                    # print(user, torch.argmax(out["user"], dim=-1))
                    # input()
                


                loss.backward()

                optimizer.step()

                epoch_loss += loss.item()/len(loader)

                if ema_alpha:
                    with torch.no_grad():
                        ema_base = ema_lambda*ema_base + (1-ema_lambda)*loss_base
                        ema_perso = ema_lambda*ema_perso + (1-ema_lambda)*loss_perso
                        ema_mixed = ema_lambda*ema_mixed + (1-ema_lambda)*loss_mixed


            #print(f"[{int(time() - start_epoch)} seconds] Epoch [{e+1:02d}/{n_epochs}]: Loss = {epoch_loss:.4f}")
            
            msg_perf = f"[{int(time() - start_epoch)} seconds] Epoch [{e+1:02d}/{n_epochs}]: Train Loss = {epoch_loss:.4f}"
            if progressive_alpha:
                msg_perf += f"(Base alpha = {alpha_base:.3f} / Perso alpha = {alpha_perso:.3f})"
            

            if val_dataset!=None:
                self.model.eval()
                target_val, pred_val = self.predict(val_dataset)
                val_f1 = f1_score(target_val, pred_val, average='macro')

                msg_perf += f" | Validation Macro F1 = {val_f1*100:.2f}"

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    self.best_model = self.model.state_dict()
                    msg_perf += " (best model!)"

            if verbose == 1:
                print(msg_perf)

            if use_scheduler:
                scheduler.step()

            if (test_dataset is not None) and (monitor_test!=-1):

                self.model.eval()
                if e%monitor_test==0:
                    print()

                    target, pred = self.predict(train_dataset)
                    print(f"Train set performances epoch {e+1}")
                    print(f"Accuracy = {accuracy_score(target, pred)*100:.2f}")
                    print(f"F1-score = {f1_score(target, pred, average='macro')*100:.2f}")

                    self.logger.info(f"Train set performances epoch {e+1}")
                    self.logger.info(f"Accuracy = {accuracy_score(target, pred)*100:.2f}")
                    self.logger.info(f"F1-score = {f1_score(target, pred, average='macro')*100:.2f}")

                    target, pred = self.predict(test_dataset)
                    print(f"Held out performances epoch {e+1}")
                    print(f"Accuracy = {accuracy_score(target, pred)*100:.2f}")
                    print(f"F1-score = {f1_score(target, pred, average='macro')*100:.2f}")

                    self.logger.info(f"Held out performances epoch {e+1}")
                    self.logger.info(f"Accuracy = {accuracy_score(target, pred)*100:.2f}")
                    self.logger.info(f"F1-score = {f1_score(target, pred, average='macro')*100:.2f}")

                    print()

        if val_dataset==None:
            self.best_model = self.model.state_dict()      


        self.model.load_state_dict(self.best_model) 

    def predict(self, test_data, batch_size=32):

        loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

        self.model.eval()

        pred, target = [], []

        with torch.no_grad():

            for (data, context, _, label) in loader:

                context, label = context.to(self.device), label.to(self.device)
                for ch in data:
                    data[ch] = data[ch].to(self.device)

                out = self.model(context, **data)

                pred.append(out["pred"].argmax(dim=-1).cpu().numpy())
                target.append(label.cpu().numpy())

        return np.concatenate(target), np.concatenate(pred)

    def predict_proba(self, test_data, batch_size=32):

        loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

        self.model.eval()

        logits, z_user, target = [], [], []

        with torch.no_grad():

            for (data, context, _, label) in loader:

                context, label = context.to(self.device), label.to(self.device)
                for ch in data:
                    data[ch] = data[ch].to(self.device)

                out = self.model(context, **data)

                logits.append(out["pred"].cpu().numpy())
                z_user.append(out["user_emb"].cpu().numpy())
                target.append(label.cpu().numpy())

        return np.concatenate(target), np.concatenate(logits), np.concatenate(z_user)
