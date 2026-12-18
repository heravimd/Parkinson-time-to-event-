"""3-D convolutional autoencoder used to derive deep radiomic features."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import zoom
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def extract_patch(volume, mask, patch_size):
    """Crop the ROI bounding box, zero voxels outside the mask, resize to `patch_size`
    and scale to [0, 1]. Returns None for an empty mask."""
    coords = np.array(np.nonzero(mask))
    if coords.size == 0:
        return None
    lo, hi = coords.min(axis=1), coords.max(axis=1) + 1
    sub = volume[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] * mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    patch = zoom(sub.astype(np.float32), [patch_size[i] / max(sub.shape[i], 1) for i in range(3)], order=1)

    # zoom can be off by one voxel: crop / pad to the exact size
    patch = patch[: patch_size[0], : patch_size[1], : patch_size[2]]
    pad = [(0, patch_size[i] - patch.shape[i]) for i in range(3)]
    if any(p[1] > 0 for p in pad):
        patch = np.pad(patch, pad)

    pmax = patch.max()
    return (patch / pmax if pmax > 0 else patch).astype(np.float32)


class ConvAutoencoder3D(nn.Module):
    """Three strided Conv3d blocks (16-32-64 channels) -> fully connected bottleneck."""

    def __init__(self, latent_dim, in_shape):
        super().__init__()
        self.in_shape = tuple(in_shape)
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv3d(16, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            enc = self.encoder(torch.zeros(1, 1, *self.in_shape))
        self._enc_shape = tuple(enc.shape[1:])
        flat = int(np.prod(self._enc_shape))
        self.fc_enc = nn.Linear(flat, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, flat)
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose3d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose3d(16, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid(),
        )

    def encode(self, x):
        return self.fc_enc(self.encoder(x).flatten(1))

    def decode(self, z):
        x = self.decoder(self.fc_dec(z).view(-1, *self._enc_shape))
        if tuple(x.shape[2:]) != self.in_shape:
            x = F.interpolate(x, size=self.in_shape, mode="trilinear", align_corners=False)
        return x

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


def train_autoencoder(model, patches, epochs, batch_size, lr, device, seed, log_every=10):
    """Unsupervised reconstruction training. Returns (model, per-epoch MSE list)."""
    model = model.to(device)
    data = TensorDataset(torch.from_numpy(patches).unsqueeze(1))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(data, batch_size=batch_size, shuffle=True, generator=gen)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    history = []
    model.train()
    for epoch in range(1, epochs + 1):
        total = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            opt.zero_grad()
            recon, _ = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            opt.step()
            total += loss.item() * batch.size(0)
        history.append(total / len(data))
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(f"  epoch {epoch:3d}/{epochs}  reconstruction MSE {history[-1]:.6f}")
    return model, history


@torch.no_grad()
def encode_patches(model, patches, device, batch_size=32):
    model.eval()
    x = torch.from_numpy(patches).unsqueeze(1)
    out = [model.encode(x[i:i + batch_size].to(device)).cpu().numpy()
           for i in range(0, len(x), batch_size)]
    return np.concatenate(out, axis=0)
