import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class ConvVAE(nn.Module):
    """
    Convolutional VAE over multimodal physiological signals.
    Input:  (B, n_modalities, seq_len)
    Output: latent mu of shape (B, latent_dim)
    """

    def __init__(self, n_modalities, seq_len, latent_dim=256,
                 channels=(32, 64, 128), kernel_size=8, dropout=0.1):
        super().__init__()
        self.latent_dim = latent_dim

        # ── Encoder ───────────────────────────────────────────────────────────
        enc = []
        in_ch = n_modalities
        for out_ch in channels:
            enc += [
                nn.Conv1d(in_ch, out_ch, kernel_size, stride=2,
                          padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            in_ch = out_ch
        self.encoder_conv = nn.Sequential(*enc)

        with torch.no_grad():
            flat_dim = self.encoder_conv(
                torch.zeros(1, n_modalities, seq_len)
            ).flatten(1).shape[1]

        self._flat_dim = flat_dim
        self._dec_ch   = channels[-1]
        self._dec_L    = flat_dim // channels[-1]

        self.fc_mu     = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

        # ── Decoder ───────────────────────────────────────────────────────────
        self.fc_dec = nn.Linear(latent_dim, flat_dim)

        dec = []
        rev = list(reversed(channels))
        for i, out_ch in enumerate(rev[1:] + [n_modalities]):
            is_last = (out_ch == n_modalities)
            dec += [
                nn.ConvTranspose1d(rev[i], out_ch, kernel_size, stride=2,
                                   padding=kernel_size // 2, output_padding=1),
                nn.Identity() if is_last else nn.BatchNorm1d(out_ch),
                nn.Identity() if is_last else nn.GELU(),
            ]
        self.decoder_conv = nn.Sequential(*dec)
        self._seq_len = seq_len

    def encode(self, x):
        h = self.encoder_conv(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z):
        h = self.fc_dec(z).view(z.size(0), self._dec_ch, self._dec_L)
        out = self.decoder_conv(h)
        return F.interpolate(out, size=self._seq_len, mode="linear", align_corners=False)

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar

    def get_embedding(self, x):
        mu, _ = self.encode(x)
        return mu


def _vae_loss(x_hat, x, mu, logvar, beta):
    recon = F.mse_loss(x_hat, x, reduction="sum") / x.size(0)
    kl    = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1).mean()
    return recon + beta * kl


def _build_signal_tensor(dataset, modalities):
    """Stack modality time-series into (N, C, L) float32 array."""
    channels = [dataset.data[mod] for mod in modalities]
    X = np.stack(channels, axis=1).astype(np.float32)   # (N, C, L)
    mu  = X.mean(axis=(0, 2), keepdims=True)
    std = X.std(axis=(0, 2), keepdims=True) + 1e-8
    return (X - mu) / std, mu, std


def train_vae_and_embed(dataset_train, dataset_test, modalities,
                        latent_dim=256, channels=(32, 64, 128),
                        epochs=30, lr=1e-3, batch_size=128, beta=1.0,
                        device="cpu"):
    """
    Train a ConvVAE on train-set signals, then extract μ embeddings
    for both train and test sets.

    Returns:
        train_emb: (N_train, latent_dim)
        test_emb:  (N_test,  latent_dim)
    """
    X_train, mu_norm, std_norm = _build_signal_tensor(dataset_train, modalities)
    X_test, _, _ = _build_signal_tensor(dataset_test, modalities)
    X_test = (X_test - mu_norm) / std_norm          # use train stats

    seq_len = X_train.shape[2]
    model   = ConvVAE(len(modalities), seq_len, latent_dim,
                      channels=channels).to(device)
    opt     = torch.optim.AdamW(model.parameters(), lr=lr)
    loader  = DataLoader(TensorDataset(torch.from_numpy(X_train)),
                         batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.
        for (x,) in loader:
            x = x.to(device)
            opt.zero_grad()
            x_hat, mu_z, logvar = model(x)
            loss = _vae_loss(x_hat, x, mu_z, logvar, beta)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() / len(loader)
        print(f"  VAE [{epoch+1:02d}/{epochs}] loss={epoch_loss:.4f}")

    def _embed(X_np):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X_np), batch_size):
                x = torch.from_numpy(X_np[i:i+batch_size]).to(device)
                out.append(model.get_embedding(x).cpu().numpy())
        return np.concatenate(out)

    train_emb, test_emb = _embed(X_train), _embed(X_test)
    del model, opt, loader
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return train_emb, test_emb
