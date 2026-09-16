#####################################################################################################
#####################################################################################################
#####       Slice-wise Reconstruction:  RestorationMAE (NN1)  +  SliceUNet2D (NN2) - UQ ON      #####
#####################################################################################################
#####################################################################################################

import sys
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from pathlib import Path

import numpy as np
import h5py
import math
import random

import wandb
wandb.login()

import matplotlib
matplotlib.use("Agg")
from matplotlib import rc
rc('text', usetex=False)
rc('font', family='serif')


###################################################################################################
###################################################################################################
#########                                  DATASET                                        #########
###################################################################################################
###################################################################################################

class ChannelFlowDataset(Dataset):
    def __init__(self, file_paths, minsmaxs,
                 x_key="X_features", y_key="Y_features", m_key="mask_up",
                 dtype=np.float32, read_half=False, keep_device=None):
        self.file_paths = list(file_paths)
        self.x_key = x_key
        self.y_key = y_key
        self.m_key = m_key
        self.mm = minsmaxs
        self.dtype = np.float16 if read_half else dtype
        self.keep_device = keep_device

        needed = (
            "u2D_min","u2D_max","v2D_min","v2D_max","w2D_min","w2D_max",
            "u_min","u_max","v_min","v_max","w_min","w_max"
        )
        for k in needed:
            assert k in self.mm, f"Falta {k} en minsmaxs"

    def __len__(self):
        return len(self.file_paths)

    @staticmethod
    def _norm(arr, lo, hi):
        return (arr - lo) / ((hi - lo) + 1e-12)

    def __getitem__(self, idx):
        fp = self.file_paths[idx]
        with h5py.File(fp, "r", swmr=True,
                       rdcc_nbytes=256*1024**2, rdcc_nslots=1_000_003) as f:
            X = f[self.x_key][...]
            Y = f[self.y_key][...]
            M = f[self.m_key][...]

        X = X[:, 1:-1, 1:-1]
        Y = Y[:, 1:-1, 1:-1, 1:-1]
        M = M[1:-1, 1:-1]

        X = X.astype(self.dtype, copy=False)
        Y = Y.astype(self.dtype, copy=False)
        M = M.astype(self.dtype, copy=False)

        X[0] = self._norm(X[0], self.mm["u2D_min"], self.mm["u2D_max"])
        X[1] = self._norm(X[1], self.mm["v2D_min"], self.mm["v2D_max"])
        X[2] = self._norm(X[2], self.mm["w2D_min"], self.mm["w2D_max"])

        Y[0] = self._norm(Y[0], self.mm["u_min"], self.mm["u_max"])
        Y[1] = self._norm(Y[1], self.mm["v_min"], self.mm["v_max"])
        Y[2] = self._norm(Y[2], self.mm["w_min"], self.mm["w_max"])

        z_mid = Y.shape[1] // 2
        y2d = Y[:, z_mid, :, :]
        y3d = Y

        X_t   = torch.from_numpy(X)
        M_t   = torch.from_numpy(M).unsqueeze(0)
        y2d_t = torch.from_numpy(y2d)
        y3d_t = torch.from_numpy(y3d)

        if self.keep_device is not None:
            X_t   = X_t.to(self.keep_device, non_blocking=True)
            M_t   = M_t.to(self.keep_device, non_blocking=True)
            y2d_t = y2d_t.to(self.keep_device, non_blocking=True)
            y3d_t = y3d_t.to(self.keep_device, non_blocking=True)

        return X_t, M_t, y2d_t, y3d_t


#####################################################################################################
#####################################################################################################
#####                            NN1:   Restoration MASK AUTOENCODER                            #####
#####################################################################################################
#####################################################################################################

def patchify(x, p, pad_mode="replicate"):
    B, C, H0, W0 = x.shape
    pad_h = (p - (H0 % p)) % p
    pad_w = (p - (W0 % p)) % p
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode=pad_mode)
    _, _, H, W = x.shape
    h = H // p
    w = W // p
    x = x.reshape(B, C, h, p, w, p)
    x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
    x = x.reshape(B, h * w, p * p * C)
    pad_info = (H0, W0, pad_h, pad_w)
    return x, h, w, pad_info

def unpatchify(tokens, p, h, w, pad_info, C=3):
    H0, W0, _, _ = pad_info
    B, N, D = tokens.shape
    assert N == h * w
    assert D == p * p * C
    x = tokens.reshape(B, h, w, p, p, C)
    x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
    x = x.reshape(B, C, h * p, w * p)
    x = x[:, :, :H0, :W0]
    return x

def PositionEmbeeding(dim, h, w, device):
    assert dim % 4 == 0, "dim must be divisible by 4 for 2D sincos"
    grid_y = torch.arange(h, device=device).float()
    grid_x = torch.arange(w, device=device).float()
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    omega = torch.arange(dim // 4, device=device).float()
    omega = 1.0 / (10000 ** (omega / (dim // 4)))
    out_y = yy.flatten()[:, None] * omega[None, :]
    out_x = xx.flatten()[:, None] * omega[None, :]
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y),
                     torch.sin(out_x), torch.cos(out_x)], dim=1)
    return pos[None, :, :]


class ResidualRefiner(nn.Module):
    def __init__(self, in_ch=4, out_ch=3, hidden=64, n_blocks=6):
        super().__init__()
        layers = [nn.Conv2d(in_ch, hidden, 3, padding=1), nn.GELU()]
        for _ in range(n_blocks - 2):
            layers += [nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU()]
        layers += [nn.Conv2d(hidden, out_ch, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.fc1(x); x = self.act(x); x = self.drop(x)
        x = self.fc2(x); x = self.drop(x)
        return x


class TransformerEncoderBlockMAE(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0, attn_drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        self.drop  = nn.Dropout(drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp   = MLP(dim, mlp_ratio, drop)

    def forward(self, x):
        x0 = self.norm1(x)
        attn_out, _ = self.attn(x0, x0, x0, need_weights=False)
        x = x + self.drop(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class RestorationMAE(nn.Module):
    def __init__(self, in_ch=3,
                 patch_size=4,
                 enc_dim=768, enc_depth=8, enc_heads=8,
                 dec_dim=256, dec_depth=4, dec_heads=8,
                 mlp_ratio=4.0, mask_ratio=0.75, patch_obs_thresh=0.5,
                 quantiles=(0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 0.90, 0.95)):
        super().__init__()
        self.in_ch = in_ch
        self.p = patch_size
        self.mask_ratio = mask_ratio
        self.patch_obs_thresh = patch_obs_thresh

        self.enc_proj   = nn.Linear(patch_size * patch_size * in_ch, enc_dim)
        self.enc_blocks = nn.ModuleList([TransformerEncoderBlockMAE(enc_dim, enc_heads, mlp_ratio=mlp_ratio)
                                         for _ in range(enc_depth)])
        self.enc_norm   = nn.LayerNorm(enc_dim)

        self.dec_proj   = nn.Linear(enc_dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.dec_blocks = nn.ModuleList([TransformerEncoderBlockMAE(dec_dim, dec_heads, mlp_ratio=mlp_ratio)
                                         for _ in range(dec_depth)])
        self.dec_norm   = nn.LayerNorm(dec_dim)

        self.quantiles = tuple(quantiles)
        self.kQ = len(self.quantiles)
        self.out_ch = self.in_ch * self.kQ

        self.dec_pred = nn.Linear(dec_dim, patch_size * patch_size * self.out_ch)
        self.refiner  = ResidualRefiner(in_ch=self.out_ch + 1, out_ch=self.out_ch, hidden=64, n_blocks=6)

        nn.init.normal_(self.mask_token, std=0.02)

    @torch.no_grad()
    def mask_from_piv(self, mask_obs, pad_info, h, w, pad_mode="replicate"):
        p = self.p
        H0, W0, pad_h, pad_w = pad_info
        mask_pad = mask_obs
        if pad_h > 0 or pad_w > 0:
            mask_pad = F.pad(mask_obs, (0, pad_w, 0, pad_h), mode=pad_mode)

        B, C, Hp, Wp = mask_pad.shape
        assert C == 1
        assert Hp == h * p and Wp == w * p
        mask_pad = mask_pad.reshape(B, C, h, p, w, p)
        mask_pad = mask_pad.permute(0, 2, 4, 3, 5, 1).contiguous()
        mask_tokens = mask_pad.reshape(B, h * w, p * p * C)
        patch_mean = mask_tokens.mean(dim=-1)
        keep = patch_mean > self.patch_obs_thresh
        return keep

    def forward(self, x_corrupt, mask_obs):
        B, C, H, W = x_corrupt.shape
        device = x_corrupt.device

        x_tokens, h, w, pad_info = patchify(x_corrupt, self.p)
        N = x_tokens.shape[1]
        keep_mask = self.mask_from_piv(mask_obs, pad_info, h, w)

        pos_enc = PositionEmbeeding(self.enc_proj.out_features, h, w, device=device)
        pos_dec = PositionEmbeeding(self.dec_proj.out_features, h, w, device=device)

        x_emb = self.enc_proj(x_tokens) + pos_enc

        x_vis_out = [None] * B
        idx_keep_list = [None] * B

        for b in range(B):
            kb = torch.nonzero(keep_mask[b], as_tuple=False).squeeze(1)
            if kb.numel() == 0:
                kb = torch.tensor([0], device=device, dtype=torch.long)
            idx_keep_list[b] = kb
            xb = x_emb[b, kb, :].unsqueeze(0)
            for blk in self.enc_blocks:
                xb = blk(xb)
            xb = self.enc_norm(xb)
            x_vis_out[b] = xb.squeeze(0)

        x_full = self.mask_token.expand(B, N, -1).clone()
        x_full = x_full + pos_dec
        for b in range(B):
            kb = idx_keep_list[b]
            vb = self.dec_proj(x_vis_out[b])
            x_full[b, kb, :] = vb + pos_dec[0, kb, :]

        for blk in self.dec_blocks:
            x_full = blk(x_full)
        x_full = self.dec_norm(x_full)

        pred_tokens = self.dec_pred(x_full)
        x_restored = unpatchify(pred_tokens, self.p, h, w, pad_info, C=self.out_ch)

        ref_in = torch.cat([x_restored, mask_obs], dim=1)
        delta  = self.refiner(ref_in)
        x_restored = x_restored + delta

        return x_restored, keep_mask

def split_quantiles(pred, in_ch, quantiles):
    B, CK, H, W = pred.shape
    K = len(quantiles)
    pred_q = pred.view(B, in_ch, K, H, W)
    q10_idx = quantiles.index(0.10) if 0.10 in quantiles else 1
    q50_idx = quantiles.index(0.50) if 0.50 in quantiles else (K // 2)
    q90_idx = quantiles.index(0.90) if 0.90 in quantiles else (K - 2)
    return pred_q, pred_q[:, :, q10_idx], pred_q[:, :, q50_idx], pred_q[:, :, q90_idx]


def denorm_uvw(arr, mm):
    out0 = arr[:, 0] * (mm["u_max"] - mm["u_min"]) + mm["u_min"]
    out1 = arr[:, 1] * (mm["v_max"] - mm["v_min"]) + mm["v_min"]
    out2 = arr[:, 2] * (mm["w_max"] - mm["w_min"]) + mm["w_min"]
    return torch.stack([out0, out1, out2], dim=1)




#####################################################################################################
#####################################################################################################
#####                       NN2:   Slice-Conditional U-Net 2D (GAN) + UQ                        #####
#####################################################################################################
#####################################################################################################

def AdaptiveGroupNorm(ch, max_groups=32):
    g = min(max_groups, ch)
    while ch % g != 0:
        g -= 1
    return nn.GroupNorm(g, ch)


def sinusoidal_embedding_1d(pos, dim):
    half = dim // 2
    emb = math.log(10000.0) / max(1, half - 1)
    emb = torch.exp(torch.arange(half, device=pos.device).float() * -emb)
    emb = pos.float()[:, None] * emb[None, :]
    return torch.cat([emb.sin(), emb.cos()], dim=1)


class FiLMConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  out_ch, 3, padding=1)
        self.norm1 = AdaptiveGroupNorm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = AdaptiveGroupNorm(out_ch)
        self.act   = nn.SiLU()
        self.film  = nn.Linear(emb_dim, 2 * out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.act(self.norm1(self.conv1(x)))
        gamma_beta = self.film(emb)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        gamma = gamma[:, :, None, None]
        beta  = beta[:,  :, None, None]
        h = h * (1.0 + gamma) + beta
        h = self.act(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class SliceUNet2D(nn.Module):
    def __init__(self, in_ch=9, out_ch_per_q=3, base_ch=64, emb_dim=128,
                 quantiles=(0.05, 0.10, 0.20, 0.40, 0.50, 0.60, 0.80, 0.90, 0.95)):
        super().__init__()
        self.emb_dim = emb_dim
        self.quantiles = tuple(quantiles)
        self.kQ = len(self.quantiles)
        self.in_ch_phys = out_ch_per_q   
        out_ch = out_ch_per_q * self.kQ  # 3 * K2

        # Embedding del indice j
        self.j_mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        c1 = base_ch
        c2 = 2 * base_ch
        c3 = 4 * base_ch
        c4 = 8 * base_ch

        # Encoder
        self.enc1 = FiLMConvBlock(in_ch, c1, emb_dim)
        self.enc2 = FiLMConvBlock(c1,    c2, emb_dim)
        self.enc3 = FiLMConvBlock(c2,    c3, emb_dim)

        # Bottleneck
        self.bot  = FiLMConvBlock(c3,    c4, emb_dim)

        # Decoder
        self.dec3 = FiLMConvBlock(c4 + c3, c3, emb_dim)
        self.dec2 = FiLMConvBlock(c3 + c2, c2, emb_dim)
        self.dec1 = FiLMConvBlock(c2 + c1, c1, emb_dim)

        # Head con K2 cuantiles
        self.head = nn.Conv2d(c1, out_ch, 3, padding=1)

        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    @staticmethod
    def _up_to(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, cond_in, j_norm):
        emb = sinusoidal_embedding_1d(j_norm, self.emb_dim)
        emb = self.j_mlp(emb)

        e1 = self.enc1(cond_in, emb)
        e2 = self.enc2(self.pool(e1), emb)
        e3 = self.enc3(self.pool(e2), emb)

        b  = self.bot(self.pool(e3), emb)
        
        d3 = self.dec3(torch.cat([self._up_to(b,  e3), e3], dim=1), emb)
        d2 = self.dec2(torch.cat([self._up_to(d3, e2), e2], dim=1), emb)
        d1 = self.dec1(torch.cat([self._up_to(d2, e1), e1], dim=1), emb)

        return self.head(d1)   # (B, 3*K2, H, W)


# PatchGAN discriminator
class PatchDiscriminator2D(nn.Module):
    def __init__(self, in_ch, base=64):
        super().__init__()
        SN = nn.utils.spectral_norm
        self.net = nn.Sequential(
            SN(nn.Conv2d(in_ch,    base,    4, 2, 1)), nn.LeakyReLU(0.2, True),
            SN(nn.Conv2d(base,     base*2,  4, 2, 1)), nn.LeakyReLU(0.2, True),
            SN(nn.Conv2d(base*2,   base*4,  4, 2, 1)), nn.LeakyReLU(0.2, True),
            SN(nn.Conv2d(base*4,   base*8,  4, 1, 1)), nn.LeakyReLU(0.2, True),
            SN(nn.Conv2d(base*8,   1,       4, 1, 1)),
        )

    def forward(self, x):
        return self.net(x)


def d_hinge(real_logits, fake_logits):
    return F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()

def g_hinge(fake_logits):
    return -fake_logits.mean()


#####################################################################################################
#####################################################################################################
#####                                       TRAIN                                               #####
#####################################################################################################
#####################################################################################################


def _load_resume(path, nn1, nn2, D, opt_nn1, opt_nn2, opt_D, sch_nn1, sch_nn2, device):
    print(f"[RESUME] Loading checkpoint: {path}")
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)  

    if isinstance(ckpt, dict) and ("nn2" in ckpt or "nn1" in ckpt):
        if "quantiles_nn2" in ckpt and tuple(ckpt["quantiles_nn2"]) != nn2.quantiles:
            print(f"  [WARN] quantiles_nn2 is different: ckpt={tuple(ckpt['quantiles_nn2'])} vs model={nn2.quantiles}")
        if "quantiles_nn1" in ckpt and tuple(ckpt["quantiles_nn1"]) != nn1.quantiles:
            print(f"  [WARN] quantiles_nn1 is different: ckpt={tuple(ckpt['quantiles_nn1'])} vs model={nn1.quantiles}")

        if "nn1" in ckpt: nn1.load_state_dict(ckpt["nn1"]); print("  - nn1 cargado")
        if "nn2" in ckpt: nn2.load_state_dict(ckpt["nn2"]); print("  - nn2 cargado")
        if "D"   in ckpt: D.load_state_dict(ckpt["D"]);     print("  - D cargado")

        if "opt_nn1" in ckpt: opt_nn1.load_state_dict(ckpt["opt_nn1"]); print("  - opt_nn1 cargado")
        if "opt_nn2" in ckpt: opt_nn2.load_state_dict(ckpt["opt_nn2"]); print("  - opt_nn2 cargado")
        if "opt_D"   in ckpt: opt_D.load_state_dict(ckpt["opt_D"]);     print("  - opt_D cargado")

        if "sch_nn1" in ckpt: sch_nn1.load_state_dict(ckpt["sch_nn1"]); print("  - sch_nn1 cargado")
        if "sch_nn2" in ckpt: sch_nn2.load_state_dict(ckpt["sch_nn2"]); print("  - sch_nn2 cargado")

        ep_done    = int(ckpt.get("epoch", 0))
        start_epoch = ep_done + 1
        best_loss   = float(ckpt.get("best_loss", float("inf")))
        best_epoch  = ep_done
        print(f"  Resuming from {start_epoch} (best_loss={best_loss:.4e})")
        return start_epoch, best_loss, best_epoch

    nn2.load_state_dict(ckpt)
    print("  Checkpoint interpreted as a raw state_dict -> loaded ONLY into nn2 (warm start)")
    print("  [WARN] No optimizer/epoch state found: starting from epoch 1 with the initial LR.")
    return 1, float("inf"), 0


def train(nn1, nn2, D,
          train_loader, device,
          checkpoints_dir,
          epochs=400,
          lr_nn1=3e-5, lr_nn2=1e-4, lr_D=1e-4,
          w_obs=1.0, w_miss=2.0, w_q=1.0, w_grad=0.1, w_cross=0.1,
          w_l1=1.0, w_grad2=0.1, lambda_adv=1e-3,
          w_q2=1.0, w_cross2=0.1,
          eps=1e-12, run=None,
          resume_path=None):

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    nn1.to(device); nn2.to(device); D.to(device)

    opt_nn1 = optim.AdamW(nn1.parameters(), lr=lr_nn1, weight_decay=0.05)
    opt_nn2 = optim.Adam (nn2.parameters(), lr=lr_nn2, betas=(0.5, 0.999), weight_decay=1e-6)
    opt_D   = optim.Adam (D.parameters(),   lr=lr_D,   betas=(0.5, 0.999))

    sch_nn1 = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_nn1, mode="min", factor=0.5, patience=15,
                                                        threshold=1e-4, min_lr=1e-6)
    sch_nn2 = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_nn2, mode="min", factor=0.5, patience=15,
                                                        threshold=1e-4, min_lr=1e-6)
    
    start_epoch = 1
    best_loss = float("inf")
    best_epoch = 0

    if resume_path is not None:
        start_epoch, best_loss, best_epoch = _load_resume(
            resume_path, nn1, nn2, D,
            opt_nn1, opt_nn2, opt_D, sch_nn1, sch_nn2, device
        )


    quantiles_nn1 = nn1.quantiles
    kQ1 = nn1.kQ
    in_ch = nn1.in_ch

    quantiles_nn2 = nn2.quantiles
    kQ2 = nn2.kQ
    in_ch_phys = nn2.in_ch_phys

    # Tensor de cuantiles NN2 reusable
    q_tensor_nn2 = torch.tensor(quantiles_nn2, device=device).view(1, 1, kQ2, 1, 1)

    best_loss = float("inf")
    best_epoch = 0


    for ep in range(start_epoch, epochs + 1):

        nn1.train(); nn2.train(); D.train()

        tr_nn1 = 0.0; tr_nn1_det = 0.0; tr_nn1_q = 0.0; tr_nn1_grad = 0.0; tr_nn1_cross = 0.0
        tr_nn2 = 0.0; tr_nn2_l1 = 0.0; tr_nn2_grad = 0.0; tr_nn2_adv = 0.0
        tr_nn2_q = 0.0; tr_nn2_cross = 0.0
        tr_D   = 0.0
        tr_close_2d = 0.0; tr_close_j = 0.0
        n_iter = 0

        for x, m, y2d, y3d in train_loader:
            x   = x.to(device,   non_blocking=True)
            m   = m.to(device,   non_blocking=True)
            y2d = y2d.to(device, non_blocking=True)
            y3d = y3d.to(device, non_blocking=True)

            B = x.shape[0]
            Nz = y3d.shape[2]
            z_mid = Nz // 2

            ###################################################################################
            ###            (A) NN1: RestorationMAE  ->  pred del slice z_mid                ###
            ###################################################################################
            pred1, _ = nn1(x, m)
            pred_q1, q10, q50, q90 = split_quantiles(pred1, in_ch, quantiles_nn1)

            mask3 = m.repeat(1, 3, 1, 1)
            obs   = mask3
            miss  = 1.0 - mask3

            err50 = (q50 - y2d).abs()
            loss_det_obs  = (err50 * obs ).sum() / (obs.sum()  + eps)
            loss_det_miss = (err50 * miss).sum() / (miss.sum() + eps)
            loss_det = w_obs * loss_det_obs + w_miss * loss_det_miss

            
            pdx = q50[..., :, 1:] - q50[..., :, :-1]
            tdx = y2d[..., :, 1:] - y2d[..., :, :-1]
            pdy = q50[..., 1:, :] - q50[..., :-1, :]
            tdy = y2d[..., 1:, :] - y2d[..., :-1, :]
            loss_grad = (pdx - tdx).abs().mean() + (pdy - tdy).abs().mean()

            q_tensor1 = torch.tensor(quantiles_nn1, device=pred1.device, dtype=pred1.dtype).view(1, 1, kQ1, 1, 1)
            targ = y2d.unsqueeze(2)
            e = targ - pred_q1
            pin = torch.maximum(q_tensor1 * e, (q_tensor1 - 1.0) * e)
            obs_w  = obs.unsqueeze(2)
            miss_w = miss.unsqueeze(2)
            loss_q_obs  = (pin * obs_w ).sum() / (obs_w.sum()  + eps)
            loss_q_miss = (pin * miss_w).sum() / (miss_w.sum() + eps)
            loss_q = w_obs * loss_q_obs + w_miss * loss_q_miss

            diffs = pred_q1[:, :, :-1] - pred_q1[:, :, 1:]
            loss_cross = torch.relu(diffs).mean()

            loss_nn1 = (
                loss_det
                + w_q     * loss_q
                + w_grad  * loss_grad
                + w_cross * loss_cross
            )

            opt_nn1.zero_grad(set_to_none=True)
            loss_nn1.backward()
            torch.nn.utils.clip_grad_norm_(nn1.parameters(), 1.0)
            opt_nn1.step()

            ###################################################################################
            ###     (B) NN2: Slice-Conditional U-Net + UQ                                   ###
            ###################################################################################
            with torch.no_grad():
                cond_in = torch.cat([q50.detach(), q10.detach(), q90.detach()], dim=1)

            opt_nn2.zero_grad(set_to_none=True)
            opt_D.zero_grad(set_to_none=True)

            loss_l1_acc    = 0.0
            loss_grad_acc  = 0.0
            loss_adv_acc   = 0.0
            loss_q_acc     = 0.0
            loss_cross_acc = 0.0
            loss_D_acc     = 0.0
            close_j_acc    = 0.0

            for j in range(Nz):
                j_idx  = torch.full((B,), j, device=device, dtype=torch.long)
                j_norm = (j_idx.float() - z_mid) / max(1, (Nz - 1) / 2.0)

                j_for_gather = j_idx.view(B, 1, 1, 1, 1).expand(B, 3, 1, y3d.shape[-2], y3d.shape[-1])
                y_j = torch.gather(y3d, 2, j_for_gather).squeeze(2)

                j_map = j_norm.view(B, 1, 1, 1).expand(B, 1, y_j.shape[-2], y_j.shape[-1])

                # (B.1) Update D 
                with torch.no_grad():
                    fake_all = nn2(cond_in, j_norm)
                    _, _, fq50_d, _ = split_quantiles(fake_all, in_ch_phys, quantiles_nn2)

                real_in = torch.cat([y_j,    cond_in.detach(), j_map], dim=1)
                fake_in = torch.cat([fq50_d, cond_in.detach(), j_map], dim=1)

                loss_D_j = d_hinge(D(real_in), D(fake_in)) / Nz
                loss_D_j.backward()
                loss_D_acc += float(loss_D_j.item()) * Nz

                # (B.2) Update G 
                for p in D.parameters():
                    p.requires_grad_(False)

                fake_all = nn2(cond_in, j_norm)                                    # (B, 3*K2, H, W)
                fake_q, fq10, fq50, fq90 = split_quantiles(fake_all, in_ch_phys, quantiles_nn2)

                # L1, grad, adv
                fake_in_g = torch.cat([fq50, cond_in.detach(), j_map], dim=1)
                fake_logits_g = D(fake_in_g)

                loss_l1_j = F.l1_loss(fq50, y_j)
                pdx2 = fq50[..., :, 1:] - fq50[..., :, :-1]
                tdx2 = y_j[...,  :, 1:] - y_j[...,  :, :-1]
                pdy2 = fq50[..., 1:, :] - fq50[..., :-1, :]
                tdy2 = y_j[...,  1:, :] - y_j[...,  :-1, :]
                loss_grad_j = (pdx2 - tdx2).abs().mean() + (pdy2 - tdy2).abs().mean()
                loss_adv_j  = g_hinge(fake_logits_g)

                # Pinball loss NN2
                e2 = y_j.unsqueeze(2) - fake_q                                     # (B, 3, K2, H, W)
                pin2 = torch.maximum(q_tensor_nn2.to(fake_q.dtype) * e2,
                                     (q_tensor_nn2.to(fake_q.dtype) - 1.0) * e2)
                loss_q_j = pin2.mean()

                # Crossing penalty: q_k <= q_{k+1}
                diffs2 = fake_q[:, :, :-1] - fake_q[:, :, 1:]
                loss_cross_j = torch.relu(diffs2).mean()

                loss_nn2_j = (
                    w_l1         * loss_l1_j
                    + w_grad2    * loss_grad_j
                    + lambda_adv * loss_adv_j
                    + w_q2       * loss_q_j
                    + w_cross2   * loss_cross_j
                ) / Nz
                loss_nn2_j.backward()

                loss_l1_acc    += float(loss_l1_j.item())
                loss_grad_acc  += float(loss_grad_j.item())
                loss_adv_acc   += float(loss_adv_j.item())
                loss_q_acc     += float(loss_q_j.item())
                loss_cross_acc += float(loss_cross_j.item())

                with torch.no_grad():
                    rel2 = (fq50 - y_j).abs() / (y_j.abs() + eps)
                    close_j_acc += float(torch.clamp(100.0 * (1.0 - rel2), 0.0, 100.0).mean().item())

                for p in D.parameters():
                    p.requires_grad_(True)

            torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
            opt_D.step()

            torch.nn.utils.clip_grad_norm_(nn2.parameters(), 1.0)
            opt_nn2.step()

            loss_l1_avg    = loss_l1_acc    / Nz
            loss_grad_avg  = loss_grad_acc  / Nz
            loss_adv_avg   = loss_adv_acc   / Nz
            loss_q_avg     = loss_q_acc     / Nz
            loss_cross_avg = loss_cross_acc / Nz
            loss_D_avg     = loss_D_acc     / Nz
            close_j_avg    = close_j_acc    / Nz

            loss_nn2_avg   = (
                w_l1         * loss_l1_avg
                + w_grad2    * loss_grad_avg
                + lambda_adv * loss_adv_avg
                + w_q2       * loss_q_avg
                + w_cross2   * loss_cross_avg
            )

            with torch.no_grad():
                rel1 = (q50 - y2d).abs() / (y2d.abs() + eps)
                close_2d = torch.clamp(100.0 * (1.0 - rel1), 0.0, 100.0).mean()

            tr_nn1       += float(loss_nn1.item())
            tr_nn1_det   += float(loss_det.item())
            tr_nn1_q     += float(loss_q.item())
            tr_nn1_grad  += float(loss_grad.item())
            tr_nn1_cross += float(loss_cross.item())

            tr_nn2       += loss_nn2_avg
            tr_nn2_l1    += loss_l1_avg
            tr_nn2_grad  += loss_grad_avg
            tr_nn2_adv   += loss_adv_avg
            tr_nn2_q     += loss_q_avg
            tr_nn2_cross += loss_cross_avg

            tr_D         += loss_D_avg
            tr_close_2d  += float(close_2d.item())
            tr_close_j   += close_j_avg
            n_iter += 1

        denom = max(1, n_iter)

        train_total = tr_nn1_det / denom + tr_nn2_l1 / denom

        sch_nn1.step(tr_nn1_det / denom)
        sch_nn2.step(tr_nn2_l1  / denom)

        print(
            f"[Epoch {ep:03d}] "
            f"tr_nn1={tr_nn1/denom:.3e}  tr_nn2={tr_nn2/denom:.3e}  tr_D={tr_D/denom:.3e}  | "
            f"nn2_q={tr_nn2_q/denom:.3e}  nn2_cross={tr_nn2_cross/denom:.3e}  | "
            f"close_2d={tr_close_2d/denom:.2f}%  close_j={tr_close_j/denom:.2f}%  | "
            f"lr_nn1={opt_nn1.param_groups[0]['lr']:.2e}  lr_nn2={opt_nn2.param_groups[0]['lr']:.2e}"
        )

        if train_total < best_loss:
            best_loss = train_total
            best_epoch = ep
            torch.save({
                "epoch": ep,
                "nn1": nn1.state_dict(),
                "nn2": nn2.state_dict(),
                "D":   D.state_dict(),
                "opt_nn1": opt_nn1.state_dict(),
                "opt_nn2": opt_nn2.state_dict(),
                "opt_D":   opt_D.state_dict(),
                "sch_nn1": sch_nn1.state_dict(),
                "sch_nn2": sch_nn2.state_dict(),
                "best_loss": best_loss,
                "quantiles_nn1": quantiles_nn1,
                "quantiles_nn2": quantiles_nn2,
            }, checkpoints_dir / "best_G_CASE1.pt")

        if run is not None:
            wandb.log({
                "epoch": ep,
                "train/nn1":       tr_nn1/denom,
                "train/nn1_det":   tr_nn1_det/denom,
                "train/nn1_q":     tr_nn1_q/denom,
                "train/nn1_grad":  tr_nn1_grad/denom,
                "train/nn1_cross": tr_nn1_cross/denom,
                "train/nn2":       tr_nn2/denom,
                "train/nn2_l1":    tr_nn2_l1/denom,
                "train/nn2_grad":  tr_nn2_grad/denom,
                "train/nn2_adv":   tr_nn2_adv/denom,
                "train/nn2_q":     tr_nn2_q/denom,
                "train/nn2_cross": tr_nn2_cross/denom,
                "train/D":         tr_D/denom,
                "train/close_2d":  tr_close_2d/denom,
                "train/close_j":   tr_close_j/denom,
                "lr_nn1":          opt_nn1.param_groups[0]["lr"],
                "lr_nn2":          opt_nn2.param_groups[0]["lr"],
                "lr_D":            opt_D.param_groups[0]["lr"],
            })

    return best_loss, best_epoch


#####################################################################################################
#####################################################################################################
#####                                        MAIN                                               #####
#####################################################################################################
#####################################################################################################

if __name__ == "__main__":
    
    train_case = "CASE1"
    
    if train_case == "CASE1":
        train_dir = Path(f".../dataset_train/CASE1")
        checkpoints_dir = Path(f".../checkpoints/CASE1")
        minsmax_file = f".../data_computed_minsmax_CASE1.h5"  
        pattern_proc = f"data_preprocessing_PIV_CASEINTER_data_3d_turbulent_channel_flow_*-DATA.h5"

    elif train_case == "CASE2":
        train_dir = Path(f".../dataset_train/CASE2")
        checkpoints_dir = Path(f".../checkpoints/CASE2")
        minsmax_file = f".../data_computed_minsmax_CASE2.h5"
        pattern_proc = f"data_preprocessing_PIV_CASE2_data_3d_turbulent_channel_flow_*-DATA.h5"

    else:
        raise ValueError(f"train_case desconocido: {train_case}")

    ##################################
    ####   B)  HYPERPARAMETERS    ####
    ##################################
    epochs = 400
    batch_size = 8
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eps = 1e-12

    resume_path = False   


    # NN1
    patch_size = 4
    enc_dim = 768
    enc_depth = 8
    enc_heads = 8
    dec_dim = 256
    dec_depth = 4
    dec_heads = 8
    patch_obs_thresh = 0.5
    quantiles_nn1 = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 0.90)

    # NN2
    base_ch_g = 64
    emb_dim_j = 128
    quantiles_nn2 = (0.05, 0.10, 0.20, 0.40, 0.50, 0.60, 0.80, 0.90, 0.95)

    # Loss weights
    w_obs    = 1.0
    w_miss   = 2.0
    w_q      = 1.0
    w_grad   = 0.1
    w_cross  = 0.1
    w_l1     = 1.0
    w_grad2  = 0.1
    lambda_adv = 1e-3
    w_q2     = 1.0   
    w_cross2 = 0.1   

    lr_nn1 = 3e-5
    lr_nn2 = 1e-4
    lr_D   = 1e-4

    #########################################################
    ###       i)   PHYSICAL PARAMETERS OF THE FLOW        ###
    #########################################################

    mesh_path = os.path.join(".../3d_turbulent_channel_flow-MESH.h5")

    with h5py.File(mesh_path, 'r') as data_file:
        x_data = data_file["x"][0, 0, 1:-1].astype(np.float64)
        y_data = data_file["y"][0, 1:-1, 0].astype(np.float64)
        z_data = data_file["z"][1:-1, 0, 0].astype(np.float64)
        
    mesh_info = {
        "x": x_data,
        "y": y_data,
        "z": z_data,
    }



    #########################################################
    ###       ii)   MINS/MAX NORMALIZATION VALUES         ###
    #########################################################


    # # # NON SPLITED DATASET Processed files
    # proc_all_files = []
    # proc_files = sorted(train_dir.glob(pattern_proc))
    # proc_all_files.extend(proc_files)


    # # SPLITED DATASET Processed files
    # # proc_all_files = []

    # # # Dataset 1
    # # proc_D1_files = sorted(train_D1_dir.glob(pattern_D1_proc))
    # # # Dataset 2
    # # proc_D2_files = sorted(train_D2_dir.glob(pattern_D2_proc))

    # # # Combine all files
    # # proc_all_files.extend(proc_D1_files)
    # # proc_all_files.extend(proc_D2_files)


    # # # Inicialize lists and min/max values for normalization
    # X_features_list = []
    # Y_features_list = []
    # u2D_min = 0; u2D_max = 0
    # v2D_min = 0; v2D_max = 0
    # w2D_min = 0; w2D_max = 0
    # u_min = 0; u_max = 0
    # v_min = 0; v_max = 0
    # w_min = 0; w_max = 0
    # # Counter for processed files
    # count = 0

    # # Iterate over all processed files to compute global min and max values for normalization
    # for file in proc_all_files:
    #     with h5py.File(file, 'r') as data_file:
    #         X_data_i = data_file['X_features'][:]
    #         Y_data_i = data_file['Y_features'][:]

    #         z_mid = Y_data_i.shape[1] // 2
    #         X_data_i = np.array(X_data_i)
    #         Y_data_i = np.array(Y_data_i)

    #         # Computation of MAX & MIN values
    #         # u2D_min Computation
    #         if X_data_i[0,1:-1,1:-1].min() < u2D_min or u2D_min ==0:
    #             u2D_min = X_data_i[0,1:-1,1:-1].min()
    #         # u2D_max Computation
    #         if X_data_i[0,1:-1,1:-1].max() > u2D_max or u2D_max ==0:
    #             u2D_max = X_data_i[0,1:-1,1:-1].max()
    #         # v2D_min Computation
    #         if X_data_i[1,1:-1,1:-1].min() < v2D_min or v2D_min ==0:
    #             v2D_min = X_data_i[1,1:-1,1:-1].min()
    #         # v2D_max Computation
    #         if X_data_i[1,1:-1,1:-1].max() > v2D_max or v2D_max ==0:
    #             v2D_max = X_data_i[1,1:-1,1:-1].max()
    #         # w2D_min Computation
    #         if X_data_i[2,1:-1,1:-1].min() < w2D_min or w2D_min ==0:
    #             w2D_min = X_data_i[2,1:-1,1:-1].min()
    #         # w2D_max Computation
    #         if X_data_i[2,1:-1,1:-1].max() > w2D_max or w2D_max ==0:
    #             w2D_max = X_data_i[2,1:-1,1:-1].max()

    #         # u_min Computation
    #         if Y_data_i[0,1:-1,:,1:-1].min() < u_min or u_min ==0:
    #             u_min = Y_data_i[0,1:-1,:,1:-1].min()
    #         # u_max Computation
    #         if Y_data_i[0,1:-1,:,1:-1].max() > u_max or u_max ==0:
    #             u_max = Y_data_i[0,1:-1,:,1:-1].max()
    #             # v_min Computation
    #         if Y_data_i[1,1:-1,:,1:-1].min() < v_min or v_min ==0:
    #             v_min = Y_data_i[1,1:-1,:,1:-1].min()
    #         # v_max Computation
    #         if Y_data_i[1,1:-1,:,1:-1].max() > v_max or v_max ==0:
    #             v_max = Y_data_i[1,1:-1,:,1:-1].max()
    #         # w_min Computation
    #         if Y_data_i[2,1:-1,:,1:-1].min() < w_min or w_min ==0:
    #             w_min = Y_data_i[2,1:-1,:,1:-1].min()
    #         # w_max Computation
    #         if Y_data_i[2,1:-1,:,1:-1].max() > w_max or w_max ==0:
    #             w_max = Y_data_i[2,1:-1,:,1:-1].max()

    #         count += 1

    # print(f"Processed {count} files for minsmax computation.")
    # print('MAX & MIN VALUES of u_2d, u_2d, u_2d, u,v & w')
    # print('u_min 2D',u2D_min)
    # print('u_max 2D',u2D_max)
    # print('v_min 2D',v2D_min)
    # print('v_max 2D',v2D_max)
    # print('w_min 2D',w2D_min)
    # print('w_max 2D',w2D_max)
    # print('u_min',u_min)
    # print('u_max',u_max)
    # print('v_min',v_min)
    # print('v_max',v_max)
    # print('w_min',w_min)
    # print('w_max',w_max)

    # # Save minsmaxs in a dictionary
    # minsmaxs = dict(u2D_min=u2D_min,u2D_max=u2D_max,v2D_min=v2D_min,v2D_max=v2D_max,w2D_min=w2D_min,w2D_max=w2D_max,
    #                 u_min=u_min,u_max=u_max,v_min=v_min,v_max=v_max,w_min=w_min,w_max=w_max)

    # # Save minsmaxs in an HDF5 file
    # with h5py.File(minsmax_file, "w") as f:
    #     grp = f.create_group("minsmaxs")
    #     for k, v in minsmaxs.items():
    #         grp.create_dataset(k, data=v)
    # print(f"Generated: {minsmax_file}")




    #########################################################
    ###         iii) DATASET & DATALOADER SETTUP          ###
    #########################################################

    # Load minsmaxs from the HDF5 file
    with h5py.File(minsmax_file, "r") as f:
        minsmaxs = {k: float(f["minsmaxs"][k][()]) for k in f["minsmaxs"].keys()}


    # NO SPLITED DATASET
    proc_all_files = []
    proc_files = sorted(train_dir.glob(pattern_proc))
    proc_all_files.extend(proc_files)


    # SPLITED DATASET 
    # proc_all_files = []
    # proc_D1_files = sorted(train_D1_dir.glob(pattern_D1_proc))
    # proc_D2_files = sorted(train_D2_dir.glob(pattern_D2_proc))
    # proc_all_files.extend(proc_D1_files)
    # proc_all_files.extend(proc_D2_files)


    # Reproducible shuffle. 
    rng = random.Random(1234)
    rng.shuffle(proc_all_files)
    train_files = proc_all_files


    # Dataset & DataLoader (solo train)
    train_dataset = ChannelFlowDataset(
        file_paths=train_files, minsmaxs=minsmaxs,
        x_key="X_features", y_key="Y_features",
        read_half=False, keep_device=None
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True,
                              persistent_workers=True, prefetch_factor=2)
    

    #########################################################
    ###          iv) MODELS & TRAINING                    ###
    #########################################################

    nn1 = RestorationMAE(
        in_ch=3, patch_size=patch_size,
        enc_dim=enc_dim, enc_depth=enc_depth, enc_heads=enc_heads,
        dec_dim=dec_dim, dec_depth=dec_depth, dec_heads=dec_heads,
        patch_obs_thresh=patch_obs_thresh,
        quantiles=quantiles_nn1,
    )

    nn2 = SliceUNet2D(
        in_ch=9, out_ch_per_q=3,
        base_ch=base_ch_g, emb_dim=emb_dim_j,
        quantiles=quantiles_nn2,
    )

    D = PatchDiscriminator2D(in_ch=3 + 9 + 1, base=64)

    run = None

    best_loss, best_epoch = train(
        nn1=nn1, nn2=nn2, D=D,
        train_loader=train_loader,
        device=device,
        checkpoints_dir=checkpoints_dir,
        minsmaxs=minsmaxs,
        mesh_info=mesh_info,
        epochs=epochs,
        lr_nn1=lr_nn1, lr_nn2=lr_nn2, lr_D=lr_D,
        w_obs=w_obs, w_miss=w_miss, w_q=w_q, w_grad=w_grad, w_cross=w_cross,
        w_l1=w_l1, w_grad2=w_grad2, lambda_adv=lambda_adv,
        w_q2=w_q2, w_cross2=w_cross2,
        eps=eps, run=run,
        resume_path=resume_path 
    )
    print(f"DONE. best_loss={best_loss:.4e}  best_epoch={best_epoch}")